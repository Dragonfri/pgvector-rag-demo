import os
from pathlib import Path
from .loader import KordocDocumentLoader,KordocLimits
from .process import KordocProcess

PROJECT_ROOT=Path(__file__).resolve().parents[3]
def _positive(name,default,cast):
    try:value=cast(os.getenv(name,str(default)))
    except ValueError as exc: raise RuntimeError(f"{name} must be positive") from exc
    if value<=0: raise RuntimeError(f"{name} must be positive")
    return value
def build_kordoc_loader_from_environment():
    node=os.getenv("RAG_KORDOC_NODE","node").strip() or "node"; configured=os.getenv("RAG_KORDOC_SCRIPT","").strip()
    script=Path(configured) if configured else PROJECT_ROOT/"runtime/kordoc/node_modules/kordoc/dist/cli.js"
    if not script.is_absolute(): script=PROJECT_ROOT/script
    if not script.is_file():
        raise RuntimeError(
            f"Kordoc runtime is not installed. Run npm ci in {PROJECT_ROOT / 'runtime/kordoc'}"
        )
    process=KordocProcess([node,str(script),"parse-worker","--protocol","2"],expected_version=os.getenv("RAG_KORDOC_VERSION","4.21.23").strip(),timeout_seconds=_positive("RAG_KORDOC_TIMEOUT_SECONDS",300.0,float),startup_timeout_seconds=_positive("RAG_KORDOC_STARTUP_TIMEOUT_SECONDS",30.0,float))
    mib=1024*1024
    loader=KordocDocumentLoader(process,KordocLimits(_positive("RAG_KORDOC_MAX_PAGES",500,int),_positive("RAG_KORDOC_MAX_MARKDOWN_MIB",20,int)*mib,_positive("RAG_KORDOC_MAX_ASSETS",200,int),_positive("RAG_KORDOC_MAX_ASSET_MIB",20,int)*mib,_positive("RAG_KORDOC_MAX_TOTAL_ASSET_MIB",200,int)*mib))
    return process,loader
