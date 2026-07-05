import asyncio
import json
import os
import time
import shutil
from datetime import datetime
from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.star import Context, Star
from astrbot.api.provider import ProviderRequest, LLMResponse
from astrbot.api import logger
from astrbot.api import AstrBotConfig
from .tools import MemoryQueryTool, MemoryAddTool, MemorySearchTool, MemoryClearTool, TodoTool, MemoTool, HistorySearchTool


class SimpleMemory(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        self.data_dir = os.path.join(os.path.dirname(__file__), "data")
        os.makedirs(self.data_dir, exist_ok=True)
        
        # 缓存用户记忆数据：{user_id: memory_data}
        self.user_memories = {}
        # 为每个用户设置独立的异步锁，防止并发冲突
        self.user_locks = {}
        # 记录用户最后活动时间，用于缓存清理
        self.last_active = {}
        
        self.context.add_llm_tools(
            MemoryQueryTool(),
            MemoryAddTool(),
            MemorySearchTool(),
            MemoryClearTool(),
            TodoTool(),
            MemoTool(),
            HistorySearchTool()
        )
        logger.info("SimpleMemory: 已注册 7 个记忆插件工具，激活了并发保护与备份自动恢复机制")

    def _get_user_dir(self, user_id: str):
        """获取用户数据目录"""
        user_dir = os.path.join(self.data_dir, user_id)
        os.makedirs(user_dir, exist_ok=True)
        return user_dir

    def _get_user_lock(self, user_id: str) -> asyncio.Lock:
        """获取或创建用户的异步锁"""
        if user_id not in self.user_locks:
            self.user_locks[user_id] = asyncio.Lock()
        return self.user_locks[user_id]

    def _cleanup_cache(self):
        """物理内存卸载：清理非活跃用户的缓存"""
        timeout = self.config.get("cache_timeout", 3600)
        if timeout <= 0: return
        
        now = time.time()
        to_remove = []
        for uid, last_time in self.last_active.items():
            if now - last_time > timeout:
                to_remove.append(uid)
        
        for uid in to_remove:
            # 只有在没有被锁定（当前没在使用）时才卸载
            lock = self.user_locks.get(uid)
            if lock and not lock.locked():
                if uid in self.user_memories: del self.user_memories[uid]
                if uid in self.last_active: del self.last_active[uid]
                # 注意：保留 lock 对象以防后续瞬时冲突，直到完全没引用
        if to_remove:
            logger.debug(f"SimpleMemory: 已从内存卸载 {len(to_remove)} 个非活跃用户缓存")

    def _load_user_memory(self, user_id: str):
        """加载用户记忆数据（支持备份自动恢复）"""
        self.last_active[user_id] = time.time()
        if user_id in self.user_memories:
            return self.user_memories[user_id]
            
        user_dir = self._get_user_dir(user_id)
        
        # 定义所有需要的文件及其对应的默认键
        files_map = {
            "summary.json": "long_term_memory",
            "conversations.json": "recent_buffer",
            "todos.json": "todos",
            "memo.json": "memo",
            "profile.json": "profile",
            "index.json": "history_index"
        }
        
        default_data = {
            "long_term_memory": "",
            "recent_buffer": [],
            "last_consolidate_time": time.time(),
            "todos": [],
            "memo": [],
            "profile": {"preferences": "", "background": "", "style": ""},
            "history_index": []
        }
        
        try:
            for filename, key in files_map.items():
                file_path = os.path.join(user_dir, filename)
                bak_path = file_path + ".bak"
                
                content = None
                # 1. 尝试加载主文件
                if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            content = json.load(f)
                    except Exception as e:
                        logger.warning(f"用户 {user_id} 文件 {filename} 解析失败: {e}")
                
                # 2. 如果主文件读取失败，尝试加载 .bak 备份
                if content is None and os.path.exists(bak_path):
                    try:
                        with open(bak_path, 'r', encoding='utf-8') as f:
                            content = json.load(f)
                        logger.info(f"用户 {user_id} 已从备份文件恢复 {filename}")
                    except:
                        pass
                
                # 3. 数据映射处理
                if content is not None:
                    if key == "long_term_memory" and isinstance(content, dict):
                        default_data[key] = content.get("content", "")
                        read_time = content.get("updated_at", 0.0)
                        default_data["last_consolidate_time"] = read_time if read_time > 0 else time.time()
                    else:
                        default_data[key] = content

        except Exception as e:
            logger.error(f"加载用户 {user_id} 记忆失败: {e}")
            
        # 兜底：如果加载完后时间依然是 0，设为当前时间
        if default_data.get("last_consolidate_time", 0.0) <= 0:
            default_data["last_consolidate_time"] = time.time()
            
        self.user_memories[user_id] = default_data
        return default_data

    def _save_user_memory(self, user_id: str):
        """保存用户记忆数据（带备份和原子写入保护）"""
        if user_id not in self.user_memories:
            return
            
        data = self.user_memories[user_id]
        user_dir = self._get_user_dir(user_id)
        
        files_to_save = {
            "summary.json": {"content": data["long_term_memory"], "updated_at": data["last_consolidate_time"]},
            "conversations.json": data["recent_buffer"],
            "todos.json": data["todos"],
            "memo.json": data["memo"],
            "profile.json": data["profile"],
            "index.json": data["history_index"]
        }
        
        try:
            import shutil
            for filename, content in files_to_save.items():
                file_path = os.path.join(user_dir, filename)
                temp_path = file_path + ".tmp"
                bak_path = file_path + ".bak"
                
                # 确保内容不为空（防止意外清空）
                if content is None: continue
                
                # 1. 尝试原子化写入临时文件
                with open(temp_path, 'w', encoding='utf-8') as f:
                    json.dump(content, f, ensure_ascii=False, indent=2)
                
                # 2. 如果原文件已存在且大小正常，先创建备份
                if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                    shutil.copy2(file_path, bak_path)
                
                # 3. 替换原文件
                if os.name == 'nt' and os.path.exists(file_path):
                    os.remove(file_path) # Windows 不允许直接覆盖已存在的文件
                os.rename(temp_path, file_path)
                
        except Exception as e:
            logger.error(f"保存用户 {user_id} 记忆失败: {e}")

    def _parse_duration(self, duration_str: str) -> int:
        """将类似 '1h30m' 的字符串解析为秒数"""
        if not duration_str or str(duration_str) == "0":
            return 0
        if isinstance(duration_str, (int, float)):
            return int(duration_str)
            
        import re
        total_seconds = 0
        # 匹配数字+单位的模式，如 1h, 30m, 15s
        pattern = re.compile(r'(\d+)([hms])')
        matches = pattern.findall(str(duration_str).lower())
        
        if not matches:
            # 尝试直接转数字（兼容旧配置）
            try:
                return int(duration_str)
            except:
                return 43200 # 无法解析时默认为 12 小时
        
        multipliers = {'h': 3600, 'm': 60, 's': 1}
        for value, unit in matches:
            total_seconds += int(value) * multipliers[unit]
        return total_seconds

    async def _call_llm_for_profile_and_summary(self, user_id, current_summary, current_profile, buffer_texts):
        """调用 LLM 进行记忆整理和画像提取，返回 (new_summary, new_profile, index_data, is_success)"""
        try:
            provider = self.context.get_using_provider()
            if not provider: return current_summary, current_profile, {"title": "", "topics": []}, False

            max_summary_len = self.config.get("memory_max_length", 400)
            
            prompt = f"""【任务：深度记忆整理】
请根据以下对话记录，执行三项任务：
1. 提取/或者更新【用户画像】：包含用户的偏好、背景信息、语言风格（简洁描述）。
2. 提炼【记忆摘要】：总结本次对话的核心内容和重要进展。
3. 生成【索引关键词】：提取对话涉及的 3-5 个核心关键词（topics）和一段适合检索的简短标题（title）。

【当前数据】
当前画像：{json.dumps(current_profile, ensure_ascii=False)}
当前摘要：{current_summary}

【最近对话】
{chr(10).join(buffer_texts)}

请严格以 JSON 格式输出结果，包含：
- "profile": {{ "preferences": "...", "background": "...", "style": "..." }}
- "summary": "详细的长记忆摘要"
- "index": {{ "title": "简短的检索标题", "topics": ["关键词1", "关键词2", ...] }}

注意：画像应该是增量更新的。仅输出 JSON，不要有其他解释。"""

            llm_resp = await provider.text_chat(prompt=prompt)
            if llm_resp and hasattr(llm_resp, 'completion_text') and llm_resp.completion_text:
                text = llm_resp.completion_text.strip()
                
                if not text:
                    logger.warning("LLM 返回内容为空")
                    return current_summary, current_profile, {"title": "", "topics": []}, False
                
                import re
                json_match = re.search(r'\{.*\}', text, re.DOTALL)
                if json_match:
                    text = json_match.group()
                
                try:
                    res = json.loads(text)
                    new_summary = res.get("summary", current_summary)
                    new_profile = res.get("profile", current_profile)
                    index_data = res.get("index", {"title": new_summary[:50], "topics": []})

                    if isinstance(new_profile, dict):
                        for k in ["preferences", "background", "style"]:
                            if k not in new_profile: new_profile[k] = current_profile.get(k, "")
                    
                    return new_summary, new_profile, index_data, True
                except Exception as e:
                    logger.warning(f"解析摘要编译结果失败: {e}. 内容: {text[:100]}")
                    return current_summary, current_profile, {"title": "", "topics": []}, False
            else:
                logger.warning("LLM 响应为空或缺失 completion_text 字段")
                return current_summary, current_profile, {"title": "", "topics": []}, False
        except Exception as e:
            logger.error(f"LLM 画像与摘要提取失败：{e}")
            return current_summary, current_profile, {"title": "", "topics": []}, False

    async def _consolidate_memory(self, user_id: str):
        """执行记忆整理（包含画像生成和索引更新）"""
        try:
            memory_data = self._load_user_memory(user_id)
            if not memory_data["recent_buffer"]:
                return

            buffer_texts = []
            for item in memory_data["recent_buffer"]:
                role = "用户" if item['role'] == 'user' else "AI"
                buffer_texts.append(f"{role}：{item['content']}")

            # new_summary, new_profile, index_info, success
            res = await self._call_llm_for_profile_and_summary(
                user_id, 
                memory_data["long_term_memory"], 
                memory_data["profile"], 
                buffer_texts
            )
            
            new_summary, new_profile, index_info, success = res
            
            # 如果模型调用失败，我们不清空缓冲区，保留数据备下次重试
            if not success:
                logger.warning(f"用户 {user_id} 记忆整理 LLM 调用失败，保留缓冲区数据备下次重试。")
                return

            # 更新索引
            index_entry = {
                "timestamp": time.time(),
                "summary": index_info.get("title") or new_summary[:100], 
                "topics": index_info.get("topics", [])
            }
            memory_data["history_index"].append(index_entry)
            if len(memory_data["history_index"]) > 100:
                memory_data["history_index"] = memory_data["history_index"][-100:]

            memory_data["long_term_memory"] = new_summary
            
            # 强制长度限制
            max_len = self.config.get("memory_max_length", 400)
            if len(memory_data["long_term_memory"]) > max_len:
                memory_data["long_term_memory"] = memory_data["long_term_memory"][:max_len-3] + "..."

            memory_data["profile"] = new_profile
            memory_data["recent_buffer"] = [] # 只有成功后才清空
            memory_data["last_consolidate_time"] = time.time()
            
            self._save_user_memory(user_id)
            logger.info(f"用户 {user_id} 深度整理完成（画像已更新）")
        except Exception as e:
            logger.error(f"深度记忆整理过程出错: {e}")

    @filter.on_llm_request()
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest):
        """在 LLM 请求前注入多维记忆到 System Prompt"""
        try:
            user_id = event.get_sender_id()
            # 记录活跃时间并执行定期清理
            self.last_active[user_id] = time.time()
            self._cleanup_cache() 
            
            async with self._get_user_lock(user_id):
                memory_data = self._load_user_memory(user_id)
                
                event._simple_memory_instance = self
                event._simple_memory_user_id = user_id
                
                injection = "\n\n### 历史背景与上下文管理"
                
                # 1. 注入用户画像
                p = memory_data.get("profile", {})
                if any(p.values()):
                    profile_str = f"\n#### 用户画像\n- 偏好：{p.get('preferences','')}\n- 背景：{p.get('background','')}\n- 风格：{p.get('style','')}"
                    injection += profile_str
                
                # 2. 注入 TODO (仅未完成)
                limit_todo = self.config.get("max_todo_injection", 5)
                todos = [t for t in memory_data.get("todos", []) if t.get("status") == "pending"]
                if todos:
                    todo_list = "\n#### 待办事项 (代办中)"
                    for t in todos[:limit_todo]:
                        todo_list += f"\n- [ ] {t['content']} (创建于: {datetime.fromtimestamp(t['created_at']).strftime('%m-%d')})"
                    injection += todo_list

                # 3. 注入备忘录 (带标签)
                limit_memo = self.config.get("max_memo_injection", 3)
                memos = memory_data.get("memo", [])
                if memos:
                    memo_list = "\n#### 备忘录 (重点记录)"
                    for m in memos[-limit_memo:]:
                        tags_str = f" [标签: {', '.join(m.get('tags', []))}]" if m.get('tags') else ""
                        memo_list += f"\n- {m['content']}{tags_str}"
                    injection += memo_list
                
                # 4. 注入记忆摘要
                ltm = memory_data.get("long_term_memory", "")
                if ltm:
                    limit_ltm = self.config.get("memory_max_length", 400)
                    if len(ltm) > limit_ltm: ltm = ltm[:limit_ltm] + "..."
                    injection += f"\n#### 长期核心背景\n{ltm}"
                
                req.system_prompt += injection
        except Exception as e:
            logger.error(f"注入记忆到 System Prompt 失败: {e}")


    @filter.on_llm_response()
    async def on_llm_response(self, event: AstrMessageEvent, resp: LLMResponse):
        """在 LLM 响应后记录对话到缓冲区"""
        try:
            user_id = event.get_sender_id()
            memory_data = self._load_user_memory(user_id)
            
            user_message = event.message_str.strip() if event.message_str else ""
            ai_response = resp.completion_text.strip() if resp and hasattr(resp, 'completion_text') and resp.completion_text else ""

            if user_message and ai_response:
                # 结构化存储
                memory_data["recent_buffer"].append({"role": "user", "content": user_message, "timestamp": time.time()})
                memory_data["recent_buffer"].append({"role": "assistant", "content": ai_response, "timestamp": time.time()})

                buffer_size_limit = self.config.get("buffer_size_limit", 50)
                if len(memory_data["recent_buffer"]) > buffer_size_limit:
                    memory_data["recent_buffer"] = memory_data["recent_buffer"][-buffer_size_limit:]

                self._save_user_memory(user_id)

                # 检查是否触发整理
                current_time = time.time()
                # 解析时间阈值 (支持 1h1m 格式)
                raw_threshold = self.config.get("consolidate_threshold", "12h")
                consolidate_threshold = self._parse_duration(raw_threshold)
                auto_buffer_count = self.config.get("auto_consolidate_buffer_count", 30)
                
                time_since_last = current_time - memory_data["last_consolidate_time"]
                buffer_len = len(memory_data["recent_buffer"])
                should_consolidate = False
                
                # 条件1：时间间隔已到，且缓冲区至少有 6 条消息（约 3 次对话往返）才整理，避免浪费
                if consolidate_threshold > 0 and time_since_last >= consolidate_threshold and buffer_len >= 6:
                    should_consolidate = True
                # 条件2：缓冲区消息条数达到自动整理阈值
                elif buffer_len >= auto_buffer_count:
                    should_consolidate = True
                
                if should_consolidate:
                    await self._consolidate_memory(user_id)
        except Exception as e:
            logger.error(f"记录对话到缓冲区失败: {e}")

    @filter.command_group("mem")
    def mem_group(self):
        pass

    @mem_group.command("status")
    async def mem_status(self, event: AstrMessageEvent):
        """查看当前记忆状态"""
        try:
            user_id = event.get_sender_id()
            memory_data = self._load_user_memory(user_id)
            
            ltm = memory_data["long_term_memory"]
            buffer_len = len(memory_data["recent_buffer"])
            last_time = memory_data["last_consolidate_time"]

            status_msg = f"【{user_id}】的记忆状态\n"
            status_msg += f"长期记忆: {ltm if ltm else '(空)'}\n"
            status_msg += f"缓冲区大小: {buffer_len} 条记录\n"
            status_msg += f"上次整理: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(last_time)) if last_time else '从未'}"
            yield event.plain_result(status_msg)
        except Exception as e:
            logger.error(f"查看记忆状态失败: {e}")
            yield event.plain_result("获取记忆状态失败")

    @mem_group.command("force_save")
    async def mem_force_save(self, event: AstrMessageEvent):
        """手动触发记忆整理"""
        try:
            user_id = event.get_sender_id()
            yield event.plain_result("正在进行记忆整理...")
            await self._consolidate_memory(user_id)
            yield event.plain_result("记忆整理完成！")
        except Exception as e:
            logger.error(f"手动记忆整理失败: {e}")
            yield event.plain_result("记忆整理失败")

    @mem_group.command("clear")
    async def mem_clear(self, event: AstrMessageEvent):
        """清空所有记忆"""
        try:
            user_id = event.get_sender_id()
            memory_data = self._load_user_memory(user_id)
            memory_data["long_term_memory"] = ""
            memory_data["recent_buffer"] = []
            memory_data["last_consolidate_time"] = time.time()
            memory_data["todos"] = []
            memory_data["memo"] = []
            memory_data["profile"] = {"preferences": "", "background": "", "style": ""}
            memory_data["history_index"] = []
            
            self._save_user_memory(user_id)
            yield event.plain_result(f"用户 {user_id} 的所有记忆、画像、待办及历史索引已彻底清空！")
        except Exception as e:
            logger.error(f"清空记忆失败: {e}")
            yield event.plain_result("清空记忆失败")

    async def terminate(self):
        """插件卸载时保存所有缓存的数据"""
        try:
            for user_id in self.user_memories:
                self._save_user_memory(user_id)
            logger.info("SimpleMemory 插件已卸载，所有用户数据已保存")
        except Exception as e:
            logger.error(f"插件卸载时保存数据失败: {e}")

