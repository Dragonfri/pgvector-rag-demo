from pydantic import BaseModel, Field


class RagRequest(BaseModel):
    user_uuid: str = Field(min_length=1, description="문서를 등록하는 사용자 식별자")
    title: str = Field(min_length=1, description="문서 제목")


class RagSearchRequest(BaseModel):
    user_uuid: str = Field(min_length=1, description="검색 대상 사용자 식별자")
    query: str = Field(min_length=1, description="검색 질문")
    top_k: int | None = Field(default=None, ge=1, le=20, description="반환할 청크 수")


class RagChatRequest(BaseModel):
    user_uuid: str = Field(min_length=1, description="검색 대상 사용자 식별자")
    question: str = Field(min_length=1, description="RAG 채팅 질문")
    top_k: int | None = Field(default=None, ge=1, le=20, description="검색할 청크 수")
