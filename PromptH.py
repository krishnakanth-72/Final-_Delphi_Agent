from pathlib import Path


class PromptHandler:
    """Load and provide access to DelphiAgent's registered prompt files."""

    PROMPT_NAMES = (
        "Evidence_Extraction_ch",
        "Evidence_Extraction_en",
        "Evidence_Verifier_ch",
        "Evidence_Verifier_en",
        "Fact_Checker_M_ch",
        "Fact_Checker_M_en",
        "Fact_Checker_N_ch",
        "Fact_Checker_N_en",
        "Fact_Checker_P_ch",
        "Fact_Checker_P_en",
        "Finalizer_ch",
        "Finalizer_en",
        "Synthesizer_ch",
        "Synthesizer_en",
    )

    def __init__(self):
        self.prompt_directory = self.get_prompt_directory()
        self.prompts = {}
        self.load_all_prompts()

    def get_prompt_directory(self):
        """Return the prompt folder beside this Python file."""
        return Path(__file__).resolve().parent / "prompt"

    def _get_prompt_directory_path(self):
        """Normalize the configured prompt directory to a Path."""
        return Path(self.prompt_directory).expanduser()

    def _validate_prompt_name(self, prompt_name):
        """Reject invalid names and path traversal without checking existence."""
        if not isinstance(prompt_name, str) or not prompt_name.strip():
            raise ValueError(f"Invalid prompt name: {prompt_name!r}")

        if (
            Path(prompt_name).name != prompt_name
            or prompt_name in {".", ".."}
            or "/" in prompt_name
            or "\\" in prompt_name
        ):
            raise ValueError(f"Invalid prompt name: {prompt_name!r}")

    def load_prompt(self, prompt_name):
        """Read one prompt as UTF-8 text."""
        self._validate_prompt_name(prompt_name)
        file_path = self._get_prompt_directory_path() / prompt_name

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Required prompt file not found: {file_path}"
            )

        try:
            content = file_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise RuntimeError(
                f"Unable to read prompt file: {file_path}"
            ) from exc

        if not content.strip():
            raise ValueError(f"Prompt file is empty: {file_path}")

        return content

    def load_all_prompts(self):
        """Load every required prompt; publish only after all succeed."""
        loaded_prompts = {
            prompt_name: self.load_prompt(prompt_name)
            for prompt_name in self.PROMPT_NAMES
        }
        self.prompts = loaded_prompts

    def handle_prompt(self, prompt_name):
        """Return the already-loaded content for a registered prompt."""
        self._validate_prompt_name(prompt_name)

        if prompt_name not in self.PROMPT_NAMES:
            raise ValueError(f"Invalid prompt name: {prompt_name!r}")

        try:
            return self.prompts[prompt_name]
        except KeyError as exc:
            raise ValueError(
                f"Prompt not available: {prompt_name}"
            ) from exc


if __name__ == "__main__":
    handler = PromptHandler()

    print("DelphiAgent Prompt Handler")
    print("-" * 35)
    print(f"Successfully loaded {len(handler.prompts)} prompts.")

    for prompt_name in handler.prompts:
        print(f"[OK] {prompt_name}")
