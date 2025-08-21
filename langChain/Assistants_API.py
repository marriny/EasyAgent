#基于 LangChain + 国产大模型 实现类 Assistants 能力
from langchain_deepseek import ChatDeepSeek#专门对接 深度求索（DeepSeek）的聊天模型 ChatOpenAI而专门对接 OpenAI 的聊天模型
import os
from dotenv import load_dotenv
from pptx import Presentation #该类是操作 PPT 的 “入口”，用于创建新的 PPT 或打开已有 PPT，可以把 Presentation 看作是一个 “PPT 文档对象”
from pptx.util import Inches #这个是用于修改默认为英寸
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
from langchain.agents import (AgentType,initialize_agent) #initialize_agent核心作用是连接 Agent 的 “思维” 与 “行动
import re#正则表达式的类
import requests
import base64 # Base64 是一种将二进制数据转换为文本的编码方式，便于在网络传输或代码中临时存储图片数据。
from io import BytesIO
from pptx.util import Pt #字体包
load_dotenv()

llm = ChatDeepSeek(
    model='deepseek-chat',
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    temperature=2,
    timeout=None,#超时设置，为了适用于长文本
    max_tokens=None,#长文本准备
    max_retries=2
)

# 工具1：生成结构化PPT大纲（包含每页配图需求）
def generate_ppt_outline(topic: str) -> str:
    """生成包含每页配图需求的结构化PPT大纲"""
    prompt = f"""
    为主题「{topic}」生成8页PPT的详细大纲，格式要求如下：
    1. 每页单独成行，格式为：序号. 标题 | 内容要点（用分号分隔）| 是否需要配图（是/否）| 配图描述（如需要）
    2. 内容要点控制在3-5个
    3. 配图描述要具体，能用于图像生成（例如："未来城市中的AI机器人，科幻风格，日落场景"）

    示例：
    1. 封面 | 2024人工智能趋势；年度报告；技术展望 | 是 | 未来感城市中的AI元素，蓝色调，科技感
    2. 目录 | 技术趋势；产业应用；挑战与机遇 | 否 |
    """
    response = llm.invoke(prompt)
    return response.content

# 工具2：生成PPT配图（调用Stable Diffusion API）
def generate_slide_image(prompt: str) -> str:
    """调用Stable Diffusion生成图片，返回Base64编码"""
    try:
        # 本地部署的SD API（如使用云端API需修改URL和认证方式）
        url = "http://localhost:7860/sdapi/v1/txt2img"
        payload = {
            "prompt": prompt + ", high quality, clear, professional, suitable for PPT",
            "negative_prompt": "blurry, low quality, text, watermark, messy",
            "steps": 30,
            "width": 1024,
            "height": 768,
            "batch_size": 1
        }

        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()  # 检查请求是否成功
        return response.json()["images"][0]  # 返回Base64编码

    except Exception as e:
        return f"图片生成失败: {str(e)}"



# 工具3：创建带配图的PPT文件
def create_ppt_with_images(outline: str, output_path:str) -> str:
    """根据大纲和配图生成完整PPT"""
    prs = Presentation()
    slide_layouts = [
        prs.slide_layouts[0],  # 封面
        prs.slide_layouts[1],  # 标题+内容
        prs.slide_layouts[5]  # 仅标题
    ]

    # 解析大纲内容
    slides_data = []
    for line in outline.split("\n"):
        line = line.strip()
        if not line:
            continue
        # 使用正则匹配大纲格式
        match = re.match(
            r'^(\d+)\.\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(是|否)\s*\|\s*(.*)$',
            line,
            re.UNICODE | re.DOTALL | re.MULTILINE
        )
        if match:
            slides_data.append({
                "index": int(match.group(1)),
                "title": match.group(2),
                "content": match.group(3).split("; "),
                "need_image": match.group(4) == "是",#True OR False
                "image_prompt": match.group(5)
            })
    print(f"解析后 slides_data 长度：{len(slides_data)}")  # 应为8
    print("slides_data 内容：", slides_data)


    if not slides_data:
        return "大纲解析失败，请检查格式"

    # 生成封面
    # slide_layouts[0]是python-pptx库默认的 “标题 + 副标题” 版式（适合封面）
    cover_slide = prs.slides.add_slide(slide_layouts[0])    #使用封面版式（索引0）
    cover_slide.shapes.title.text = slides_data[0]["title"] #封面主标题
    subtitle = cover_slide.placeholders[1]                  # 获取副标题占位符
    subtitle.text = "自动生成PPT | 2025.8.8"                  # 副标题内容

    # 生成内容页
    for slide_info in slides_data[1:]:  # 跳过封面 （1 是起始索引，1：是从元素第二个开始）
        slide = prs.slides.add_slide(slide_layouts[1]) #标题加内容格式

        # 设置标题
        slide.shapes.title.text = slide_info["title"]

        # 设置内容
        content_placeholder = slide.placeholders[1] #获取正文占位符
        tf = content_placeholder.text_frame         #获取文本框对象
        tf.clear()                                  #清除占位符默认文本（如“单击此处添加文本”）
        for point in slide_info["content"]:
            p = tf.add_paragraph()   # 添加一个段落
            p.text = point.strip()   # 段落文本（去除首尾空格）
            p.level = 0              # 段落级别（0=一级项目符号，1=二级，以此类推）
            p.font.size = Pt(14)     #字体大小

        # 添加图片（如果需要）
        if slide_info["need_image"] and slide_info["image_prompt"]:
            # 调用图片生成工具
            img_b64 = generate_slide_image(slide_info["image_prompt"])
            if "图片生成失败" not in img_b64:
                # 解码Base64并插入PPT
                img_data = base64.b64decode(img_b64)# 转为二进制数据
                img_stream = BytesIO(img_data) # 转为内存文件流

                # 设置图片位置和大小
                left = Inches(3)
                top = Inches(3.5)
                height = Inches(4)
                slide.shapes.add_picture(img_stream, left, top, height=height)

    # 保存PPT
    prs.save(output_path)
    return f"PPT生成成功，路径：{os.path.abspath(output_path)}"

# 定义 CreatePPTWithImages 工具的参数模型
class CreatePPTInput(BaseModel):
    outline: str = Field(description="PPT的结构化大纲内容，按行分隔的字符串")
    output_path: str = Field(description="PPT文件的保存路径（如 '2025_ai_trends.pptx'）")

# 多参数工具必须用 StructuredTool，并指定 args_schema
create_ppt_tool = StructuredTool(
    name="CreatePPTWithImages",
    func=create_ppt_with_images,  # 你的函数（接收 outline 和 output_path 两个参数）
    description="根据大纲生成带配图的PPT",
    args_schema=CreatePPTInput  # 关联上面定义的参数模型 类似于JSON Schema
)

# 定义 GeneratePPTOutline 工具的参数模型
class GenerateOutlineInput(BaseModel):
    topic: str = Field(description="PPT的主题，例如'2024人工智能趋势'、'公司年度总结'")

generate_outline_tool = StructuredTool(
    name="GeneratePPTOutline",
    func=generate_ppt_outline,
    # 工具描述：告诉Agent这个工具的用途和参数
    description="根据输入的主题生成PPT的结构化大纲，输出格式为每行一张幻灯片，包含标题、内容要点、是否需要配图和配图描述。",
    args_schema=GenerateOutlineInput # 关联参数模型 JSON Schema
)

tools = [generate_outline_tool, create_ppt_tool]  # 替换原有的 CreatePPTWithImages 工具



agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    handle_parsing_errors=True  # 处理解析错误
)




# 用户需求

# 执行 Agent
result = agent.invoke(
    f"""
    请按照以下步骤处理用户需求：
    1. 调用GeneratePPTOutline工具，输入主题「2025人工智能趋势」
    2. 调用CreatePPTWithImages工具，必须传入两个参数：
       - outline：第一步生成的大纲内容
       - output_path：'2025_ai_trends.pptx' （保存路径）
    """
)
print(result)



