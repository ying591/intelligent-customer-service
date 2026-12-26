class ConversationManager:
    """按 session_id 保存多轮对话历史。"""

    def __init__(self, max_history: int = 20):
        self.max_history = max_history
        self.sessions = {}

    def get_history(self, session_id: str):
        return list(self.sessions.get(session_id, []))

    def add_message(self, session_id: str, role: str, content: str):
        history = self.sessions.setdefault(session_id, [])
        history.append({"role": role, "content": content})
        self.sessions[session_id] = history[-self.max_history * 2:]

    def clear_session(self, session_id: str):
        self.sessions.pop(session_id, None)
