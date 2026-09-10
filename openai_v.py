import openai 
from llmprovider import LLMProvider
class OpenAIClient(LLMProvider):
    name = "openai"
    def call(self,system_prompt:str,user_prompt:str)->str:
        client = openai.OpenAI(api_key=self.api_key)
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            self._check_quota_error(e)
