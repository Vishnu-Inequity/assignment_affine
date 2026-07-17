import uuid
import hashlib
from sqlalchemy import create_engine, Column, String, Integer, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

DATABASE_URL = "sqlite:///./cardiotrack_qa.db"
Base = declarative_base()

class DocumentNode(Base):
    __tablename__ = 'document_nodes'
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    version = Column(Integer, nullable=False)
    heading = Column(String, nullable=False)
    level = Column(Integer, nullable=False)
    body_text = Column(String, nullable=True)
    content_hash = Column(String, nullable=False)
    node_path = Column(String, nullable=False)
    parent_id = Column(String, ForeignKey('document_nodes.id'), nullable=True)

    @staticmethod
    def calculate_hash(heading: str, level: int, body_text: str) -> str:
        payload = f"{heading}|{level}|{body_text or ''}"
        return hashlib.sha256(payload.encode('utf-8')).hexdigest()

class SelectionNode(Base):
    __tablename__ = 'selection_nodes'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    selection_id = Column(String, ForeignKey('selections.id'))
    node_id = Column(String, ForeignKey('document_nodes.id'))

class Selection(Base):
    __tablename__ = 'selections'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False)
    version_pinned = Column(Integer, nullable=False)

# Local JSON Mock Document Store for LLM Outputs
# Maps Selection ID -> List of Generated Test Cases + Parent Hash Map
MOCK_NOSQL_STORE = {}

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    Base.metadata.create_all(bind=engine)