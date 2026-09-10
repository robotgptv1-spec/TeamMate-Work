import json
from dataclasses import dataclass, field
from openai_v import OpenAIClient
from gemini import GeminiClient
import os
import re
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file
from quotaexceed import QuotaExceededError
def safe_json_parse(text: str) -> dict:
    """Strip markdown code fences etc. before parsing JSON."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)
@dataclass
class ProjectState:
    prompt: str
    planning: str = ""
    files: list = field(default_factory=list)
    code: dict = field(default_factory=dict)

    @property
    def pending_files(self):
        return [f for f in self.files if f not in self.code]

    def to_dict(self):
        return {
            "prompt": self.prompt,
            "planning": self.planning,
            "files": self.files,
            "code": self.code,
        }

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
            
class MultiLLMWork:
    """
    Multiple LLM providers ek relay team ki tarah kaam karte hain.
    Agar ek provider ka quota khatam ho jaaye, agla provider usi
    saved state se continue karta hai -- kaam dobara se shuru nahi hota.

    on_event(event: dict) optional callback -- UI/SSE ke liye. Events:
      {"type": "log", "message": str}
      {"type": "provider_status", "provider": str, "status": "active"|"success"|"quota_exceeded"|"error"}
      {"type": "file_written", "filename": str}
      {"type": "done", "output_dir": str}
      {"type": "paused", "pending_files": list}
    """

    def __init__(self, prompt: str, claude_key: str = None,
                 openai_key: str = None, gemini_key: str = None,
                 output_dir: str = "multi_llm_project", on_event=None):
        self.output_dir = output_dir
        self.state_path = os.path.join(output_dir, "_state.json")
        self.on_event = on_event or (lambda e: None)
        os.makedirs(output_dir, exist_ok=True)

        # Provider chain -- order = priority. Skip providers with no key.
        self.providers = []
        # if claude_key:
        #     self.providers.append(ClaudeProvider(claude_key))
        if openai_key:
            self.providers.append(OpenAIClient(openai_key))
        if gemini_key:
            self.providers.append(GeminiClient(gemini_key))

        if not self.providers:
            raise ValueError("Kam se kam ek LLM ki API key do bhai.")

        # Resume from disk if a previous run was interrupted
        if os.path.exists(self.state_path):
            self._log("📂 Purana incomplete project mila, resume kar raha hoon...")
            self.state = ProjectState.load(self.state_path)
        else:
            self.state = ProjectState(prompt=prompt)

    def _log(self, message: str):
        print(message)
        self.on_event({"type": "log", "message": message})

    def _status(self, provider: str, status: str):
        self.on_event({"type": "provider_status", "provider": provider, "status": status})

    def _run_step(self, system_prompt: str, user_prompt: str) -> dict:
        """Try each provider in order until one succeeds."""
        last_error = None
        for provider in self.providers:
            try:
                self._log(f"🤖 {provider.name} is working on it...")
                self._status(provider.name, "active")
                raw = provider.call(system_prompt, user_prompt)
                self._status(provider.name, "success")
                return safe_json_parse(raw)
            except QuotaExceededError as e:
                self._log(f"⚠️  {provider.name} quota khatam: {e}. Next provider try kar raha hoon...")
                self._status(provider.name, "quota_exceeded")
                last_error = e
                continue
            except json.JSONDecodeError as e:
                self._log(f"⚠️  {provider.name} ne invalid JSON diya, next provider try kar raha hoon...")
                self._status(provider.name, "error")
                last_error = e
                continue
        raise RuntimeError(f"Sabhi providers fail ho gaye. Last error: {last_error}")

    def _plan(self):
        if self.state.planning and self.state.files:
            self._log("✓ Planning already ban chuki hai, skip kar raha hoon.")
            return

        system = ("You are the Lead Architect. Only plan the project and list files. "
                   "Do NOT write code. Return strictly valid JSON, no markdown fences.")
        user = f"""User Request: {self.state.prompt}

Return strictly in JSON format:
{{
    "planning": "Detailed logical steps to build this project",
    "files": ["index.html", "style.css", "script.js"]
}}"""
        result = self._run_step(system, user)
        self.state.planning = result.get("planning", "")
        self.state.files = result.get("files", [])
        self.state.save(self.state_path)

    def _code(self):
        while self.state.pending_files:
            system = ("You are the Lead Programmer. Write complete, functional, "
                       "production-ready code. Return strictly valid JSON, no markdown fences.")
            user = f"""Project Plan:
{self.state.planning}

All files needed: {self.state.files}
Already completed (do NOT rewrite these): {list(self.state.code.keys())}
Files you must write now: {self.state.pending_files}

Return strictly in JSON format:
{{
    "code": {{
        "filename1.ext": "full code content",
        "filename2.ext": "full code content"
    }}
}}"""
            result = self._run_step(system, user)
            new_code = result.get("code", {})
            if not new_code:
                raise RuntimeError("Provider ne koi code nahi diya, ruk raha hoon.")

            self.state.code.update(new_code)
            self.state.save(self.state_path)
            self._write_files(new_code)

    def _write_files(self, code_dict: dict):
        for filename, content in code_dict.items():
            path = os.path.join(self.output_dir, filename)
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            self._log(f"✓ Created: {path}")
            self.on_event({"type": "file_written", "filename": filename})

    def build(self):
        self._log(f"🏗️  {len(self.providers)} providers available: {[p.name for p in self.providers]}")
        self._plan()
        self._log(f"📝 Plan ready:\n{self.state.planning}")
        self._code()

        if not self.state.pending_files:
            os.remove(self.state_path)  # cleanup -- project complete
            self._log(f"🎉 Project complete! Check '{self.output_dir}'")
            self.on_event({"type": "done", "output_dir": self.output_dir})
        else:
            self._log(f"⏸️  Ruk gaya. Pending files: {self.state.pending_files}")
            self._log("Dobara chalao -- wahi se continue hoga.")
            self.on_event({"type": "paused", "pending_files": self.state.pending_files})


if __name__ == "__main__":
    team = MultiLLMWork(
        prompt="Make a beautiful chatbot  UI with dark mode toggle using HTML, CSS, JS",
        claude_key=os.environ.get("ANTHROPIC_API_KEY"),
        openai_key=os.environ.get("OPENAI_API_KEY"),
        gemini_key=os.environ.get("GEMINI_API_KEY"),
        output_dir="chatbot_project",
    )
    team.build()
