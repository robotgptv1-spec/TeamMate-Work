from llmprovider import LLMProvider
class GeminiClient(LLMProvider):
    name = "gemini"
    from google import genai
    def call(self, system_prompt: str, user_prompt: str) -> str:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=self.api_key)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.2,
        )
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash", contents=user_prompt, config=config
            )
            return response.text
        except Exception as e:
            self._check_quota_error(e)