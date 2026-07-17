import os
import difflib
from fastapi import FastAPI, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from database import SessionLocal, init_db, DocumentNode, Selection, SelectionNode, MOCK_NOSQL_STORE
from parser import parse_pdf_manual

app = FastAPI(title="Regulated Medical Device Traceability Engine", version="1.0.0")

# Initialize SQLite schemas upon startup
init_db()

# Initialize Gemini Client (uses GEMINI_API_KEY environment variable)
ai_client = genai.Client()

# Dependency injection for DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Pydantic Schemas for Strict Response Construction
class TestCase(BaseModel):
    test_case_id: str = Field(description="Unique system ID format e.g., TC_OVERPRESSURE_01")
    action_steps: list[str] = Field(description="Step-by-step physical manual testing instructions.")
    expected_result: str = Field(description="Verifiable metric response or display verification text from monitor.")

class QACompilationSchema(BaseModel):
    test_cases: list[TestCase] = Field(min_items=3, max_items=5)

class SelectionRequest(BaseModel):
    name: str
    version_pinned: int
    node_ids: list[str]

# --- API Endpoints ---

@app.post("/ingest", summary="Parse and structuralize a medical device manual PDF")
def ingest_document(file_path: str, version: int = Query(..., description="Document generation e.g., 1 or 2"), db: Session = Depends(get_db)):
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Target manual document PDF not found at path location.")
    
    parsed_nodes = parse_pdf_manual(file_path, version)
    
    # Commit structures to database
    for node in parsed_nodes:
        db.add(node)
    db.commit()
    
    return {"status": "Success", "injected_nodes_count": len(parsed_nodes), "version": version}

@app.get("/browse", summary="Get hierarchical root paths of the document tree")
def browse_sections(version: int = 1, db: Session = Depends(get_db)):
    nodes = db.query(DocumentNode).filter(DocumentNode.version == version).all()
    return [{"id": n.id, "heading": n.heading, "path": n.node_path, "hash": n.content_hash} for n in nodes]

@app.get("/node/{node_id}/diff", summary="Evaluate structural differences for a specific section path across versions")
def evaluate_node_diff(node_id: str, db: Session = Depends(get_db)):
    target_node = db.query(DocumentNode).filter(DocumentNode.id == node_id).first()
    if not target_node:
        raise HTTPException(status_code=404, detail="Target node identifier not found.")
    
    # Trace the logical counterpart node using structural path matching
    counterpart = db.query(DocumentNode).filter(
        DocumentNode.node_path == target_node.node_path,
        DocumentNode.version != target_node.version
    ).first()
    
    if not counterpart:
        return {"status": "UNCHANGED", "message": "No cross-version counterpart path exists to establish comparison."}
        
    if target_node.content_hash == counterpart.content_hash:
        return {"status": "IDENTICAL", "path": target_node.node_path}
        
    diff = list(difflib.ndiff(
        (target_node.body_text or "").splitlines(), 
        (counterpart.body_text or "").splitlines()
    ))
    
    return {
        "status": "MODIFIED",
        "path": target_node.node_path,
        "diff_summary": "\n".join(diff)
    }

@app.post("/selections", summary="Create a version-pinned snapshot selection")
def create_selection(payload: SelectionRequest, db: Session = Depends(get_db)):
    selection = Selection(name=payload.name, version_pinned=payload.version_pinned)
    db.add(selection)
    db.commit()
    
    for n_id in payload.node_ids:
        # Verify node validity matches the requested selection baseline version
        node = db.query(DocumentNode).filter(DocumentNode.id == n_id, DocumentNode.version == payload.version_pinned).first()
        if not node:
            raise HTTPException(status_code=400, detail=f"Node ID {n_id} is invalid for document version {payload.version_pinned}.")
        
        db.add(SelectionNode(selection_id=selection.id, node_id=node.id))
    db.commit()
    
    return {"selection_id": selection.id, "pinned_version": selection.version_pinned}

@app.post("/selections/{selection_id}/generate", summary="Generate QA verification parameters via Structured LLM schemas")
def generate_qa_tests(selection_id: str, force_regenerate: bool = False, db: Session = Depends(get_db)):
    selection = db.query(Selection).filter(Selection.id == selection_id).first()
    if not selection:
        raise HTTPException(status_code=404, detail="Target historical collection selection does not exist.")
    
    # Idempotency Cache Layer Check
    if selection_id in MOCK_NOSQL_STORE and not force_regenerate:
        return {"source": "cache", "data": MOCK_NOSQL_STORE[selection_id]}
        
    # Reconstruct document text context from selection nodes
    sel_nodes = db.query(SelectionNode).filter(SelectionNode.selection_id == selection_id).all()
    context_payloads = []
    historical_hashes = {}
    
    for sn in sel_nodes:
        node = db.query(DocumentNode).filter(DocumentNode.id == sn.node_id).first()
        if node:
            context_payloads.append(f"Section: {node.heading}\nContext Text:\n{node.body_text}")
            historical_hashes[node.node_path] = node.content_hash
            
    full_context = "\n\n---\n\n".join(context_payloads)
    
    prompt = f"""
    You are an expert embedded software medical systems verification engineer.
    Analyze the following technical device specifications and generate between 3 to 5 highly structured QA Test Cases.
    Each test case must explicitly test boundary safety limits, failure paths, or display criteria outlined.

    System Specifications Context:
    {full_context}
    """
    
    try:
        # Call Gemini using Structured Output routing
        response = ai_client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=QACompilationSchema,
                temperature=0.1
            ),
        )
        
        # Parse output safely matching schema expectations
        structured_json = QACompilationSchema.model_validate_json(response.text)
        
        # Save payload to NoSQL store along with reference hashes for tracking change impacts
        storage_block = {
            "selection_id": selection_id,
            "version_generated_under": selection.version_pinned,
            "test_cases": structured_json.model_dump()["test_cases"],
            "snapshot_hashes": historical_hashes
        }
        MOCK_NOSQL_STORE[selection_id] = storage_block
        
        return {"source": "live_generation", "data": storage_block}
        
    except Exception as err:
        raise HTTPException(status_code=502, detail=f"LLM Generation pipeline execution failed: {str(err)}")

@app.get("/selections/{selection_id}/test-cases", summary="Retrieve test profiles along with live staleness analysis")
def get_selection_test_cases(selection_id: str, db: Session = Depends(get_db)):
    if selection_id not in MOCK_NOSQL_STORE:
        raise HTTPException(status_code=404, detail="No generated verification test cases found for this selection profile.")
        
    cached_data = MOCK_NOSQL_STORE[selection_id]
    snapshot_hashes = cached_data["snapshot_hashes"]
    
    staleness_report = {}
    document_is_stale = False
    
    # Query current highest operational text structure nodes (Version 2) to evaluate shifts
    for path, old_hash in snapshot_hashes.items():
        current_active_node = db.query(DocumentNode).filter(
            DocumentNode.node_path == path,
            DocumentNode.version == 2 # Testing against newest active configuration release
        ).first()
        
        if not current_active_node:
            staleness_report[path] = "DELETED_OR_UNTRACKED_IN_LATEST_VERSION"
            document_is_stale = True
        elif current_active_node.content_hash != old_hash:
            staleness_report[path] = "STALE_TEXT_MUTATED"
            document_is_stale = True
        else:
            staleness_report[path] = "INTEGRITOUS_STABLE"
            
    return {
        "selection_id": selection_id,
        "is_stale_against_latest_release": document_is_stale,
        "impact_matrix": staleness_report,
        "test_cases": cached_data["test_cases"]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
    