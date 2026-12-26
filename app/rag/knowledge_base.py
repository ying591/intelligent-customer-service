import os
from typing import List, Optional

from config import config


def _is_skippable_line(line: str) -> bool:
    line = line.strip()
    if not line:
        return True
    if line.startswith("【") and line.endswith("】"):
        return True
    return line.startswith("#")


class KnowledgeBase:
    """从目录加载 txt、md、docx、pdf 知识文档。"""

    def __init__(self, kb_dir: Optional[str] = None):
        self.kb_dir = kb_dir or config.KNOWLEDGE_BASE_DIR
        self.documents: List[str] = []
        self.embeddings = None

    def add_documents(self, docs: List[str]):
        self.documents.extend(docs)

    def load_from_directory(self) -> int:
        self.documents.clear()
        if not os.path.exists(self.kb_dir):
            print(f"知识库目录不存在：{self.kb_dir}")
            return 0

        loaded_count = 0
        for filename in sorted(os.listdir(self.kb_dir)):
            filepath = os.path.join(self.kb_dir, filename)
            if not os.path.isfile(filepath):
                continue

            if filename.endswith((".txt", ".md")):
                count = self._load_text_file(filepath)
            elif filename.endswith(".docx"):
                count = self._load_docx_file(filepath)
            elif filename.endswith(".pdf"):
                count = self._load_pdf_file(filepath)
            else:
                continue

            loaded_count += count
            print(f"已加载：{filename}（{count} 条）")

        print(f"共加载 {loaded_count} 条知识")
        return loaded_count

    def _load_text_file(self, filepath: str) -> int:
        with open(filepath, "r", encoding="utf-8") as file:
            lines = [
                line.strip()
                for line in file
                if not _is_skippable_line(line)
            ]
        self.documents.extend(lines)
        return len(lines)

    def _load_docx_file(self, filepath: str) -> int:
        from docx import Document

        document = Document(filepath)
        paragraphs = [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if not _is_skippable_line(paragraph.text)
        ]
        self.documents.extend(paragraphs)
        return len(paragraphs)

    def _load_pdf_file(self, filepath: str) -> int:
        from pypdf import PdfReader

        pages = []
        for page in PdfReader(filepath).pages:
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(text)
        self.documents.extend(pages)
        return len(pages)

    def get_all(self) -> List[str]:
        return self.documents

    def size(self) -> int:
        return len(self.documents)
