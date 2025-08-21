from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt,Command
from langgraph.prebuilt import create_react_agent
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import os
load_dotenv()


llm = ChatDeepSeek(
    model='deepseek-chat',
    api_key=os.environ.get('DeepSeek_API_KEY'),
    base_url=os.environ.get('DEEPSEEK_BASE_URL'),
    temperature=0
)



# An example of a sensitive tool that requires human review / approval
def book_hotel(hotel_name: str):
    """Book a hotel"""
    response = interrupt(
        f"Trying to call `book_hotel` with args {{'hotel_name': {hotel_name}}}. "
        "Please approve or suggest edits."
    )
    if response["type"] == "accept":
        pass
    elif response["type"] == "edit":
        hotel_name = response["args"]["hotel_name"]
    else:
        raise ValueError(f"Unknown response type: {response['type']}")
    return f"Successfully booked a stay at {hotel_name}."

checkpointer = InMemorySaver()

agent = create_react_agent(
    model=llm,
    tools=[book_hotel],
    checkpointer=checkpointer,
)

config = {
   "configurable": {
      "thread_id": "1"
   }
}

class InputModel(BaseModel):
    messages: list[HumanMessage]

input_data = InputModel(
    messages=[HumanMessage('"book a stay at McKittrick hotel')],
)
for chunk in agent.stream(
    input_data,
    config
):
    print(chunk)
    print("\n")

user_input= input()
# 2. 使用Command恢复流程（模拟人类反馈）
print("===== 恢复流程（人类反馈） =====")
# 选择以下一种反馈方式：
# 方式1：接受预订
resume_command = Command(resume={"type": user_input})
# 方式2：修改酒店
# resume_command = Command(resume={"type": "edit", "args": {"hotel_name": "Hilton Hotel"}})
# 方式3：拒绝预订
# resume_command = Command(resume={"type": "reject"})

# 发送恢复命令，继续流程
for chunk in agent.stream(resume_command, config):
    print(chunk)
    print("\n")