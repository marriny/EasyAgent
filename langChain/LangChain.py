from dotenv import load_dotenv
load_dotenv()
import os

#设置提示模板
from langchain.prompts import PromptTemplate
prompt1 = PromptTemplate(
    template='请以JSON格式返回{flower}的花语，JSON结构包含"flower"和"meaning"两个字段。',
    input_variables= ['flower']

)

# prompt2 = PromptTemplate.from_template('我喜欢{name}')

#设置大模型
DEEPSEEK_MODEL = "deepseek-chat"
from langchain_openai import ChatOpenAI
model = ChatOpenAI(
    model=DEEPSEEK_MODEL,
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    temperature=0,
    model_kwargs={
        "response_format": {"type": "json_object"}
    }
)
# #导入LangSmith客户端
# from langsmith import Client
# langsmith_client = Client()
#
# # 新增：导入LangSmith回调
# from langchain.callbacks import LangChainTracer
# tracer = LangChainTracer(client=langsmith_client)

#设置输出解析器
from langchain.schema.output_parser import StrOutputParser
output_parser = StrOutputParser()
#构建链
chain = prompt1|model|output_parser
result = chain.invoke({'flower':'水仙花'})
print(result)


# result = chain.invoke(
# {'flower':'水仙花'},
# config = {"callbacks": [tracer]}
#                           )
# # 获取最后一次运行的 run_id
# run_id = tracer.last_run_id if hasattr(tracer, 'last_run_id') else None
#
# print(result)
#
# if run_id:
#     langsmith_client.create_feedback(
#         run_id=run_id,
#         key="user_satisfaction",
#         score=1.0,
#         comment="回复准确，符合预期")
#     print(f"反馈已提交，run_id: {run_id}")
# else:
#     print("未获取到run_id，无法提交反馈")










