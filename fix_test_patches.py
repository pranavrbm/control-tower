#!/usr/bin/env python3
"""Script to update test file patches from old module paths to control_tower.* paths."""

import re
from pathlib import Path

# Files to update
TEST_FILES = [
    "tests/test_dashboard.py",
    "tests/test_ml.py",
    "tests/test_api.py",
    "tests/test_data.py",
    "tests/test_llm_and_schemas.py",
    "tests/test_mcp_servers.py",
    "tests/test_optimizer.py",
    "tests/test_optimizer_bruteforce.py",
    "tests/test_rag.py",
    "tests/test_sim_events_eval.py",
    "tests/test_agents.py",
]

# Replacement patterns for patch targets - using regex
PATCH_REPLACEMENTS = [
    # Dashboard patches
    (r'patch\("dashboard\.app\.', r'patch("control_tower.dashboard.app.'),
    (r'patch\("dashboard\.', r'patch("control_tower.dashboard.'),
    # API patches
    (r'patch\("api\.main\.', r'patch("control_tower.api.main.'),
    (r'patch\("api\.', r'patch("control_tower.api.'),
    # ML patches
    (r'patch\("ml\.train\.', r'patch("control_tower.ml.train.'),
    (r'patch\("ml\.predict\.', r'patch("control_tower.ml.predict.'),
    (r'patch\("ml\.', r'patch("control_tower.ml.'),
    # Agents patches
    (r'patch\("agents\.nodes\.', r'patch("control_tower.agents.nodes.'),
    (r'patch\("agents\.', r'patch("control_tower.agents.'),
    # Core patches
    (r'patch\("core\.llm\.', r'patch("control_tower.core.llm.'),
    (r'patch\("core\.', r'patch("control_tower.core.'),
    # Events patches
    (r'patch\("events\.', r'patch("control_tower.events.'),
    # Eval patches
    (r'patch\("eval\.', r'patch("control_tower.eval.'),
    # Optimizer patches
    (r'patch\("optimizer\.', r'patch("control_tower.optimizer.'),
    # RAG patches
    (r'patch\("rag\.retrieve\.', r'patch("control_tower.rag.retrieve.'),
    (r'patch\("rag\.ingest\.', r'patch("control_tower.rag.ingest.'),
    (r'patch\("rag\.', r'patch("control_tower.rag.'),
    # Sim patches
    (r'patch\("sim\.simulator\.', r'patch("control_tower.sim.simulator.'),
    (r'patch\("sim\.', r'patch("control_tower.sim.'),
    # Schemas patches
    (r'patch\("schemas\.', r'patch("control_tower.schemas.'),
    # MCP servers patches
    (r'patch\("mcp_servers\.suppliers\.', r'patch("control_tower.mcp_servers.suppliers.'),
    (
        r'patch\("mcp_servers\.supply_chain_server\.',
        r'patch("control_tower.mcp_servers.supply_chain_server.',
    ),
    (r'patch\("mcp_servers\.', r'patch("control_tower.mcp_servers.'),
    # Events patches
    (r'patch\("events\.bus\.', r'patch("control_tower.events.bus.'),
    (r'patch\("events\.', r'patch("control_tower.events.'),
    # Dashboard patches
    (r'patch\("dashboard\.app\.', r'patch("control_tower.dashboard.app.'),
    (r'patch\("dashboard\.', r'patch("control_tower.dashboard.'),
    # API patches
    (r'patch\("api\.main\.', r'patch("control_tower.api.main.'),
    (r'patch\("api\.', r'patch("control_tower.api.'),
    # Optimizer patches
    (r'patch\("optimizer\.', r'patch("control_tower.optimizer.'),
    # Events patches
    (r'patch\("events\.', r'patch("control_tower.events.'),
    # RAG patches
    (r'patch\("rag\.', r'patch("control_tower.rag.'),
    # Sim patches
    (r'patch\("sim\.simulator\.', r'patch("control_tower.sim.simulator.'),
    (r'patch\("sim\.', r'patch("control_tower.sim.'),
    # Schemas patches
    (r'patch\("schemas\.', r'patch("control_tower.schemas.'),
    # MCP servers patches
    (r'patch\("mcp_servers\.', r'patch("control_tower.mcp_servers.'),
    # Events patches
    (r'patch\("events\.', r'patch("control_tower.events.'),
]

# Import statement replacements for subprocess tests
IMPORT_REPLACEMENTS = [
    # ML imports in subprocess
    (r"from ml\.calibration import", "from control_tower.ml.calibration import"),
    (r"from ml\.data import", "from control_tower.ml.data import"),
    (r"from ml\.predict import", "from control_tower.ml.predict import"),
    (r"from ml\.train import", "from control_tower.ml.train import"),
    (r"from ml import", "from control_tower.ml import"),
    # Core imports
    (r"from core\.config import", "from control_tower.core.config import"),
    (r"from core\.llm import", "from control_tower.core.llm import"),
    (r"from core import", "from control_tower.core import"),
    # Optimizer imports
    (r"from optimizer\.assumptions import", "from control_tower.optimizer.assumptions import"),
    (r"from optimizer\.options import", "from control_tower.optimizer.options import"),
    (
        r"from optimizer\.mitigation_solver import",
        "from control_tower.optimizer.mitigation_solver import",
    ),
    (r"from optimizer import", "from control_tower.optimizer import"),
    # ML imports
    (r"from ml\.calibration import", "from control_tower.ml.calibration import"),
    (r"from ml\.data import", "from control_tower.ml.data import"),
    (r"from ml\.predict import", "from control_tower.ml.predict import"),
    (r"from ml\.train import", "from control_tower.ml.train import"),
    (r"from ml import", "from control_tower.ml import"),
    # Agents imports
    (r"from agents\.graph import", "from control_tower.agents.graph import"),
    (r"from agents\.nodes import", "from control_tower.agents.nodes import"),
    (r"from agents\.state import", "from control_tower.agents.state import"),
    (r"from agents import", "from control_tower.agents import"),
    # API imports
    (r"from api\.main import", "from control_tower.api.main import"),
    (r"from api\.schemas import", "from control_tower.api.schemas import"),
    (r"from api import", "from control_tower.api import"),
    # Events imports
    (r"from events\.bus import", "from control_tower.events.bus import"),
    (r"from events import", "from control_tower.events import"),
    # Eval imports
    (r"from eval\.benchmark import", "from control_tower.eval.benchmark import"),
    (r"from eval import", "from control_tower.eval import"),
    # RAG imports
    (r"from rag\.ingest import", "from control_tower.rag.ingest import"),
    (r"from rag\.retrieve import", "from control_tower.rag.retrieve import"),
    (r"from rag import", "from control_tower.rag import"),
    # Optimizer imports
    (r"from optimizer\.options import", "from control_tower.optimizer.options import"),
    (
        r"from optimizer\.mitigation_solver import",
        "from control_tower.optimizer.mitigation_solver import",
    ),
    (r"from optimizer import", "from control_tower.optimizer import"),
    # RAG imports
    (r"from rag\.retrieve import", "from control_tower.rag.retrieve import"),
    (r"from rag import", "from control_tower.rag import"),
    # Schemas imports
    (r"from schemas import", "from control_tower.schemas import"),
    # Sim imports
    (r"from sim\.scenarios import", "from control_tower.sim.scenarios import"),
    (r"from sim\.simulator import", "from control_tower.sim.simulator import"),
    (r"from sim import", "from control_tower.sim import"),
    # MCP servers imports
    (r"from mcp_servers\.suppliers import", "from control_tower.mcp_servers.suppliers import"),
    (r"from mcp_servers import", "from control_tower.mcp_servers import"),
    # Events imports
    (r"from events\.bus import", "from control_tower.events.bus import"),
    (r"from events import", "from control_tower.events import"),
    # Dashboard imports
    (r"from dashboard import", "from control_tower.dashboard import"),
]


def update_file(filepath: Path) -> bool:
    """Update patches and imports in a single file."""
    content = filepath.read_text(encoding="utf-8")
    original_content = content

    # Update patch targets - using regex for more flexible matching
    for old, new in PATCH_REPLACEMENTS:
        content = re.sub(old, new, content)

    # Update import statements
    for old, new in IMPORT_REPLACEMENTS:
        content = content.replace(old, new)

    if content != original_content:
        filepath.write_text(content, encoding="utf-8")
        return True
    return False


def main() -> None:
    base = Path(__file__).parent
    updated = 0
    for rel_path in TEST_FILES:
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
