from pathlib import Path
import subprocess


SOURCE_DIR = Path(__file__).resolve().parent
DOCS_DIR = SOURCE_DIR.parent
ROOT_DIR = DOCS_DIR.parent

# Sphinx build directory
SPHINX_BUILD_DIR = DOCS_DIR / "build"

# Doxygen XML directory
DOXYGEN_XML_DIR = SPHINX_BUILD_DIR / "xml"

# Generate Doxygen documentation
DOXYGEN_XML_DIR.mkdir(parents=True, exist_ok=True)
DOXYFILE = ROOT_DIR / "Doxyfile"

# Generate Doxygen XML before Sphinx processes the documentation
subprocess.run(
    ["doxygen", str(DOXYFILE)],
    cwd=ROOT_DIR,
    check=True,
)

# Project information
project = "Ten"
copyright = "2026, Marc Nawman"
author = "Marc Nawman"

# Extensions
extensions = [
    "breathe",
]

# Breathe configuration
breathe_projects = {
    "ten": str(DOCS_DIR / "xml"),
}

breathe_default_project = "ten"

# General configuration
templates_path = ["_templates"]
exclude_patterns = []

# HTML output
html_theme = "alabaster"
