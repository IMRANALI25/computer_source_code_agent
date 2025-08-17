# 🔐 Imports Libraries if using Google Colab
import os
from dotenv import load_dotenv, find_dotenv
from agents import (
    Agent,
    Runner,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    set_tracing_disabled,
)

# 🔑🔐 Step 1: Setup for Gemini Api Key (Key Name is Case Sensitive)
_: bool = load_dotenv(find_dotenv())

# 🟰 Assign Gemini API Key to variable
gemini_api_key: str | None = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set in the environment variables.")
else:
    # comment:
    print("Gemini API Key loaded successfully.")

# 🌐 Step 2: Client Setup for Connecting to Gemini
# 🔎 Tracing Disabled
set_tracing_disabled(disabled=True)

# ⚙️ Initialize LLM Service

client: AsyncOpenAI = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

# 🎲 Initialize LLM Model
model: OpenAIChatCompletionsModel = OpenAIChatCompletionsModel(
    openai_client=client,
    model="gemini-2.5-flash",
)

# 🕵🏽 Create Agent
computer_agent: Agent = Agent(
    name="Computer Agent",
    instructions="""You are a helpful assistant 
                              that can answer Computer Science questions.
                              You can help with programming, algorithms,
                              data structures, and more. 
                              You can Generate Source Code/Programs
                              in Python, Javascript, C languages.""",
    model=model,
)

math_agent: Agent = Agent(
    name="Mathematics Agent",
    instructions="""You are a helpful Mathematics assistant 
                    that can answer All Maths related questions.
                    You can help with Algebra, Geometry,
                    Calculus, and more.
                    You can Generate Source Code/Programs
                    in Python""",
    model=model,
)


# 🏃Running Agent Synchronously
def main():
    # Run the agent with a sample question
    result: Runner = Runner.run_sync(
        computer_agent,
        """ Create a generic program that randomly pick/use
            input integer number from range 1 - 1000. 
            Then Create a computer program which outputs 
            a MATH TABLE from the input number. 
            The output table must  consists of 30 rows 1 - 30.            
            The Source Program should be in Python, 
            JavaScript and C Languages.
            The output should be in a well-formatted manner.""",
    )

    # Print the response
    print(result.final_output)

    result2: Runner = Runner.run_sync(
        math_agent,
        """ Create a generic program 
    that can solve any mathematical problem including
    algebra, geometry, calculus, and more.
    The program should be able to take input from the user
    and provide a solution to the problem.
    The output should be in a well-formatted manner.""",
    )

    # Print the response
    print(result2.final_output)


# 💡Call main() method
if __name__ == "__main__":
    main()
