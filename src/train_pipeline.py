from src.pipeline import build_project_artifacts


if __name__ == "__main__":
    build_project_artifacts(force=True)
    print("Project artifacts generated successfully.")
