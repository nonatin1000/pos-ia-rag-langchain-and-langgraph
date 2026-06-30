import importlib.util

for name in ("mock_graph", "rag_graph"):
    path = f"langchain/{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(name, "OK")
