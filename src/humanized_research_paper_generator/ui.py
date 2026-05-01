import gradio as gr
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from .loaders import SUPPORTED_EXTENSIONS, load_document
from .vector_db import initialize_vector_db
from .writer import run_paper_writting_plan


class AppState:
    retriever: VectorStoreRetriever | None = None


def upload_files(uploaded_files) -> str:
    if not uploaded_files:
        return "No files uploaded. Please upload files before initializing."

    all_documents: list[Document] = []
    skipped: list[str] = []
    errors: list[str] = []

    for file_info in uploaded_files:
        file_path = file_info.name
        try:
            extension = file_path.lower().rsplit(".", 1)
            ext = f".{extension[-1]}" if len(extension) == 2 else ""
            if ext not in SUPPORTED_EXTENSIONS:
                skipped.append(file_path)
                continue
            all_documents.extend(load_document(file_path))
        except Exception as exc:
            errors.append(f"{file_path}: {exc}")

    if not all_documents:
        return "Failed to process documents. Please check your files or upload them again."

    _, retriever = initialize_vector_db(all_documents)
    AppState.retriever = retriever

    parts = [
        f"Success! Processed {len(all_documents)} document chunks and initialized the Vector Database."
    ]
    if skipped:
        parts.append(f"Skipped unsupported files: {len(skipped)}")
    if errors:
        parts.append("Errors:\n" + "\n".join(errors))
    return "\n".join(parts)


def submit_request(topic: str) -> tuple[str, str]:
    if not topic or not topic.strip():
        return "", "Please provide a topic before generating a paper."
    return run_paper_writting_plan(topic, AppState.retriever)


def build_ui() -> gr.Blocks:
    with gr.Blocks() as demo:
        gr.Markdown("# Humanized Research Paper Generator")
        gr.Markdown("Upload files and define a topic to generate a human-style paper")

        with gr.Row():
            with gr.Column(scale=1):
                file_input = gr.File(
                    label="Upload Documents",
                    file_count="multiple",
                    file_types=list(SUPPORTED_EXTENSIONS),
                )
                upload_files_button = gr.Button("Upload documents", variant="secondary")
                topic_input = gr.Textbox(
                    label="Paper topic",
                    placeholder="e.g., Flutter performance for multiplatform apps",
                    lines=3,
                )
                create_paper_button = gr.Button("Create paper", variant="primary")
                status_output = gr.Textbox(
                    label="System Status", interactive=False, lines=5
                )

            with gr.Column(scale=2):
                with gr.Tab("AI-written style paper"):
                    draft = gr.Markdown("")
                with gr.Tab("Humanized paper"):
                    paper = gr.Markdown("")

        upload_files_button.click(
            fn=upload_files,
            inputs=file_input,
            outputs=status_output,
        )

        create_paper_button.click(
            fn=submit_request,
            inputs=topic_input,
            outputs=[draft, paper],
        )

    return demo


def launch(**launch_kwargs) -> None:
    demo = build_ui()
    demo.launch(**launch_kwargs, theme=gr.themes.Soft())
