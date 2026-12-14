#!/usr/bin/env python3
"""Script to update all imports from old style to control_tower.* style."""

from pathlib import Path

# Files to update (excluding __init__.py files)
FILES_TO_UPDATE = [
    "src/control_tower/agents/graph.py",
    "src/control_tower/agents/nodes.py",
    "src/control_tower/agents/state.py",
    "src/control_tower/api/main.py",
    "src/control_tower/api/schemas.py",
    "src/control_tower/core/llm.py",
    "src/control_tower/dashboard/app.py",
    "src/control_tower/eval/benchmark.py",
    "src/control_tower/mcp_servers/supply_chain_server.py",
    "src/control_tower/ml/predict.py",
    "src/control_tower/ml/train.py",
    "src/control_tower/optimizer/assumptions.py",
    "src/control_tower/optimizer/mitigation_solver.py",
    "src/control_tower/optimizer/options.py",
    "src/control_tower/rag/ingest.py",
    "src/control_tower/rag/retrieve.py",
    "src/control_tower/sim/scenarios.py",
    "src/control_tower/sim/simulator.py",
]

# Replacement patterns: (old_pattern, new_pattern)
REPLACEMENTS = [
    # Schema imports
    (r"from schemas import", "from control_tower.schemas import"),
    (r"import schemas", "import control_tower.schemas"),
    # Core imports
    (r"from core\.config import", "from control_tower.core.config import"),
    (r"from core\.llm import", "from control_tower.core.llm import"),
    (r"from core import", "from control_tower.core import"),
    # Agents imports
    (r"from agents\.graph import", "from control_tower.agents.graph import"),
    (r"from agents\.nodes import", "from control_tower.agents.nodes import"),
    (r"from agents\.state import", "from control_tower.agents.state import"),
    (r"from agents import", "from control_tower.agents import"),
    # API imports
    (r"from api\.schemas import", "from control_tower.api.schemas import"),
    (r"from api import", "from control_tower.api import"),
    # Dashboard imports
    (r"from dashboard import", "from control_tower.dashboard import"),
    # Eval imports
    (r"from eval import", "from control_tower.eval import"),
    # Events imports
    (r"from events\.bus import", "from control_tower.events.bus import"),
    (r"from events import", "from control_tower.events import"),
    # ML imports
    (r"from ml\.calibration import", "from control_tower.ml.calibration import"),
    (r"from ml\.data import", "from control_tower.ml.data import"),
    (r"from ml\.predict import", "from control_tower.ml.predict import"),
    (r"from ml\.train import", "from control_tower.ml.train import"),
    (r"from ml import", "from control_tower.ml import"),
    # Optimizer imports
    (r"from optimizer\.assumptions import", "from control_tower.optimizer.assumptions import"),
    (
        r"from optimizer\.mitigation_solver import",
        "from control_tower.optimizer.mitigation_solver import",
    ),
    (r"from optimizer\.options import", "from control_tower.optimizer.options import"),
    (r"from optimizer import", "from control_tower.optimizer import"),
    # RAG imports
    (r"from rag\.ingest import", "from control_tower.rag.ingest import"),
    (r"from rag\.retrieve import", "from control_tower.rag.retrieve import"),
    (r"from rag import", "from control_tower.rag import"),
    # Sim imports
    (r"from sim\.scenarios import", "from control_tower.sim.scenarios import"),
    (r"from sim\.simulator import", "from control_tower.sim.simulator import"),
    (r"from sim import", "from control_tower.sim import"),
    # MCP servers
    (r"from mcp_servers\.suppliers import", "from control_tower.mcp_servers.suppliers import"),
    (r"from mcp_servers import", "from control_tower.mcp_servers import"),
    # Events
    (r"from events\.bus import", "from control_tower.events.bus import"),
    (r"from events import", "from control_tower.events import"),
    # Dashboard
    (r"from dashboard import", "from control_tower.dashboard import"),
    # Prompts
    (r"from prompts import", "from control_tower.prompts import"),
]


def update_file(filepath: Path) -> bool:
    """Update imports in a single file."""
    content = filepath.read_text(encoding="utf-8")
    original_content = content

    for old, new in REPLACEMENTS:
        content = content.replace(old, new)

    if content != original_content:
        filepath.write_text(content, encoding="utf-8")
        return True
    return False


def main() -> None:
    base = Path(__file__).parent
    updated = 0
    for rel_path in FILES_TO_UPDATE:
        filepath = base / rel_path
        if filepath.exists():
            if update_file(filepath):
                print(f"Updated: {rel_path}")
                updated += 1
            else:
                print(f"No changes: {rel_path}")
        else:
            print(f"NOT FOUND: {rel_path}")

    print(f"\nTotal files updated: {updated}")


if __name__ == "__main__":
    main()
