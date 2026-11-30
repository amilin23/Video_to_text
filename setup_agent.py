"""Point an ElevenLabs Agent at our Qwen (Custom LLM) through the API, without the dashboard's LLM page.

Usage:
    python setup_agent.py                 # reads .env.private
    python setup_agent.py .env.public     # or another credentials file

Reads ELEVENLABS_API_KEY, ELEVENLABS_AGENT_ID, QWEN_API_KEY, QWEN_BASE_URL and QWEN_MODEL from the file.
It saves QWEN_API_KEY as a secret in your ElevenLabs workspace (so the key is not stored in the agent
itself), then sets the agent's LLM to Custom LLM with that URL, model and secret. Only the LLM part
of the agent is changed; its prompt, voice and other settings stay as they are.
The ElevenLabs API key needs the "ElevenLabs Agents" permission with write access.
"""

from __future__ import annotations

import sys
from datetime import datetime

from dotenv import dotenv_values

NEEDED = ("ELEVENLABS_API_KEY", "ELEVENLABS_AGENT_ID", "QWEN_API_KEY", "QWEN_BASE_URL", "QWEN_MODEL")


def llm_config(base_url: str, model: str, secret_id: str) -> dict:
    """The part of the agent's settings that makes it use our Qwen."""
    return {"agent": {"prompt": {
        "llm": "custom-llm",
        "custom_llm": {
            "url": base_url.rstrip("/"),          # e.g. https://provider/v1 (ElevenLabs adds /chat/completions)
            "model_id": model,
            "api_key": {"secret_id": secret_id},
            "api_type": "chat_completions",
        },
    }}}


def main() -> None:
    env_file = sys.argv[1] if len(sys.argv) > 1 else ".env.private"
    env = dotenv_values(env_file)
    missing = [name for name in NEEDED if not env.get(name)]
    if missing:
        sys.exit(f"Set {', '.join(missing)} in {env_file}.")
    try:
        from elevenlabs.client import ElevenLabs
    except ImportError:
        sys.exit("setup_agent.py needs the ElevenLabs package: pip install elevenlabs")

    client = ElevenLabs(api_key=env["ELEVENLABS_API_KEY"])
    agent_id = env["ELEVENLABS_AGENT_ID"]
    try:
        secret = client.conversational_ai.secrets.create(
            name=f"qwen-api-key-{datetime.now():%Y%m%d-%H%M%S}", value=env["QWEN_API_KEY"])
        client.conversational_ai.agents.update(
            agent_id, conversation_config=llm_config(env["QWEN_BASE_URL"], env["QWEN_MODEL"], secret.secret_id))
        agent = client.conversational_ai.agents.get(agent_id)
    except Exception as exc:                        # show ElevenLabs' own message
        sys.exit(f"ElevenLabs refused the change: {exc}")

    prompt = agent.conversation_config.agent.prompt
    custom = prompt.custom_llm
    print(f"Agent {agent_id}: LLM = {prompt.llm}")
    if custom is not None:
        print(f"  Custom LLM URL:   {custom.url}\n  Custom LLM model: {custom.model_id}")
    print("Done. Test it with 'Talk to agent' on the dashboard, or run: python agent_session.py")


if __name__ == "__main__":
    main()
