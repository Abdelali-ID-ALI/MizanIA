# Third-party components and licensing

The lock file pins Python dependency versions. Installing the locked distributions installs their upstream license notices. The principal components include LangChain and LangGraph under MIT, and MLflow and Streamlit under Apache 2.0. Preserve the applicable upstream notices if redistributing those distributions. Docker base images and system tools retain their own terms.

Ollama and the model blobs are installed separately. The [Qwen3](https://ollama.com/library/qwen3:4b-instruct) and [Qwen3.5](https://ollama.com/library/qwen3.5:4b-q4_K_M) tags provide their own model terms. The verified Qwen3.5 manifest carries an Apache 2.0 license layer. The local installer downloads the Ollama archive from its upstream release and verifies its pinned digest. No model weights, third-party distributions or generated database are checked in.

The project license awaits owner selection. This review candidate has no project redistribution grant yet. Third-party terms do not select a license for the repository.
