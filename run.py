from src.config import load_settings
from src.graph import build_graph



def main() -> None:
    settings = load_settings()
    app = build_graph(settings)
    result = app.invoke({"warnings": []})

    print("Workflow completed.")
    print(f"DOCX: {result.get('docx_path', 'N/A')}")
    print(f"Scenes: {len(result.get('storyboard', []))}")
    print(f"Video: {result.get('output_video', 'N/A')}")
    print(f"Output: {result.get('output_json', 'N/A')}")

    warnings = result.get("warnings", [])
    if warnings:
        print("Warnings:")
        for w in warnings:
            print(f"- {w}")


if __name__ == "__main__":
    main()
