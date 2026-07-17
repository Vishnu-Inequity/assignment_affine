import re
import pdfplumber
from database import DocumentNode

def parse_pdf_manual(pdf_path: str, version: int) -> list[DocumentNode]:
    nodes = []
    current_text_block = []
    
    # Regex to catch explicit sections (e.g., "1. Device Overview", "2.1.1.1 Battery Life")
    header_pattern = re.compile(r'^(\d+(?:\.\d+)*)\.?\s+(.*)$')
    
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            # 1. Extract and process tabular structures cleanly first
            tables = page.extract_tables()
            table_strings = []
            for table in tables:
                # Format internal tables into markdown layouts for hashing & prompt fidelity
                for row in table:
                    if any(row):
                        table_strings.append("| " + " | ".join([str(cell or '').replace('\n', ' ') for cell in row]) + " |")
            
            text = page.extract_text() or ""
            lines = text.split("\n")
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                match = header_pattern.match(line)
                if match:
                    # Flush the structural content gathered from the preceding section block
                    if nodes and current_text_block:
                        nodes[-1].body_text = "\n".join(current_text_block)
                        nodes[-1].content_hash = DocumentNode.calculate_hash(nodes[-1].heading, nodes[-1].level, nodes[-1].body_text)
                        current_text_block = []
                    
                    section_num = match.group(1)
                    title = match.group(2)
                    level = len(section_num.split('.'))
                    
                    new_node = DocumentNode(
                        version=version,
                        heading=f"{section_num} {title}",
                        level=level,
                        node_path=""  # Resolved dynamically in tree post-processing pass
                    )
                    nodes.append(new_node)
                else:
                    # Append paragraph prose lines
                    current_text_block.append(line)
            
            # Append tables to the end of the active section block if they exist
            if table_strings:
                current_text_block.extend(table_strings)
                
        # Final cleanup flush
        if nodes and current_text_block:
            nodes[-1].body_text = "\n".join(current_text_block)
            nodes[-1].content_hash = DocumentNode.calculate_hash(nodes[-1].heading, nodes[-1].level, nodes[-1].body_text)

    # Topological Ancestry Resolution Pass
    for i, node in enumerate(nodes):
        # Infer parent node by tracing backward to find the closest ancestor with a lesser structural depth
        parent = None
        for potential_parent in reversed(nodes[:i]):
            if potential_parent.level < node.level:
                parent = potential_parent
                break
        
        if parent:
            node.parent_id = parent.id
            node.node_path = f"{parent.node_path}/{node.heading}"
        else:
            node.node_path = f"/{node.heading}"
            
    return nodes