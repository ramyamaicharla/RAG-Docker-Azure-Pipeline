"""
text_splitter.py
-----------------
Splits long document text into overlapping chunks so each chunk stays
within a reasonable size for embedding + retrieval.

Uses a simple, dependency-light recursive character splitter (no
LangChain required), but the interface mirrors LangChain's splitter
so it's easy to swap in later if needed.
"""

from typing import List, Dict


class TextSplitter:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Order matters: try to split on paragraph, then sentence, then word.
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def _split_text(self, text: str) -> List[str]:
        chunks = self._recursive_split(text, self.separators)
        if self.chunk_overlap > 0 and len(chunks) > 1:
            overlapped = [chunks[0]]
            for i in range(1, len(chunks)):
                max_overlap = min(self.chunk_overlap, max(0, self.chunk_size - len(chunks[i])))
                prev_tail = chunks[i - 1][-max_overlap:] if max_overlap > 0 else ""
                overlapped.append(prev_tail + chunks[i])
            return overlapped
        return chunks

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator == "":
            # Base case: hard split by character length
            chunks = []
            for start in range(0, len(text), self.chunk_size):
                piece = text[start : start + self.chunk_size]
                if piece.strip():
                    chunks.append(piece)
            return chunks

        splits = text.split(separator)
        chunks = []
        current_chunk = ""

        for part in splits:
            candidate = (current_chunk + separator + part) if current_chunk else part
            if len(candidate) <= self.chunk_size:
                current_chunk = candidate
            else:
                if current_chunk and current_chunk.strip():
                    chunks.append(current_chunk)
                if len(part) > self.chunk_size:
                    # Part itself is too big -> recurse with finer separators
                    chunks.extend(self._recursive_split(part, remaining_separators))
                    current_chunk = ""
                else:
                    current_chunk = part

        if current_chunk and current_chunk.strip():
            chunks.append(current_chunk)

        return chunks

    def split_documents(self, documents: List[Dict]) -> List[Dict]:
        """
        Args:
            documents: [{"text": ..., "metadata": {...}}, ...]

        Returns:
            [{"text": chunk, "metadata": {..., "chunk_id": int}}, ...]
        """
        chunked_documents = []
        for doc in documents:
            chunks = self._split_text(doc["text"])
            for i, chunk in enumerate(chunks):
                chunked_documents.append(
                    {
                        "text": chunk,
                        "metadata": {
                            **doc["metadata"],
                            "chunk_id": i,
                        },
                    }
                )
        return chunked_documents
