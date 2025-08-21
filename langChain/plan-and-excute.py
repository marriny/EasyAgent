import os
from dotenv import load_dotenv
from langchain_experimental.plan_and_execute import (PlanAndExecute,load_agent_executor,load_chat_planner)
# 最新导入路径
from langchain.chains import LLMChain
from langchain_deepseek import ChatDeepSeek
from langchain_core.tools import StructuredTool,Tool
from pydantic import BaseModel, Field

# 加载环境变量
load_dotenv()
DEEPSEEK_API_KEY = os.getenv("DeepSeek_API_KEY")

# 初始化DeepSeek模型
llm = ChatDeepSeek(
    model="deepseek-chat",
    api_key=DEEPSEEK_API_KEY,
    temperature=0.2, # 较低的温度使输出更确定,
    base_url='DEEPSEEK_BASE_URL'
)


# 模拟物流管理系统的数据
class LogisticsSystem:
    def __init__(self):
        # 模拟库存数据
        self.inventory = {
            "上海仓": {"手机": 100, "电脑": 50, "平板": 75},
            "北京仓": {"手机": 80, "电脑": 60, "平板": 40},
            "广州仓": {"手机": 120, "电脑": 40, "平板": 90}
        }

        # 模拟车辆数据
        self.vehicles = {
            "货车1": {"状态": "空闲", "位置": "上海", "容量": 1000},
            "货车2": {"状态": "运输中", "位置": "上海-北京", "容量": 2000},
            "货车3": {"状态": "空闲", "位置": "广州", "容量": 1500}
        }

        # 模拟订单数据
        self.orders = {
            "订单1": {"商品": "手机", "数量": 20, "目的地": "南京", "状态": "待处理"},
            "订单2": {"商品": "电脑", "数量": 10, "目的地": "深圳", "状态": "处理中"},
            "订单3": {"商品": "平板", "数量": 30, "目的地": "成都", "状态": "已发货"}
        }

    # 库存查询工具
    def check_inventory(self, warehouse: str, product: str) -> str:
        """查询指定仓库的商品库存"""
        if warehouse not in self.inventory:
            return f"错误：仓库 {warehouse} 不存在"
        if product not in self.inventory[warehouse]:
            return f"错误：仓库 {warehouse} 中没有 {product}"
        return f"仓库 {warehouse} 中 {product} 的库存为 {self.inventory[warehouse][product]}"

    # 车辆状态查询工具
    def check_vehicle_status(self, vehicle_id: str) -> str:
        """查询指定车辆的状态"""
        if vehicle_id not in self.vehicles:
            return f"错误：车辆 {vehicle_id} 不存在"
        status = self.vehicles[vehicle_id]
        return f"车辆 {vehicle_id} 状态：{status['状态']}，位置：{status['位置']}，容量：{status['容量']}"

    # 订单状态查询工具
    def check_order_status(self, order_id: str) -> str:
        """查询指定订单的状态"""
        if order_id not in self.orders:
            return f"错误：订单 {order_id} 不存在"
        order = self.orders[order_id]
        return f"订单 {order_id} 状态：{order['状态']}，商品：{order['商品']}，数量：{order['数量']}，目的地：{order['目的地']}"

    # 分配车辆工具
    def assign_vehicle(self, vehicle_id: str, order_id: str) -> str:
        """为订单分配车辆"""
        if vehicle_id not in self.vehicles:
            return f"错误：车辆 {vehicle_id} 不存在"
        if order_id not in self.orders:
            return f"错误：订单 {order_id} 不存在"

        vehicle = self.vehicles[vehicle_id]
        if vehicle["状态"] != "空闲":
            return f"错误：车辆 {vehicle_id} 不是空闲状态，无法分配"

        # 更新车辆状态
        self.vehicles[vehicle_id]["状态"] = "运输中"
        self.vehicles[vehicle_id]["位置"] = f"{vehicle['位置']}-{self.orders[order_id]['目的地']}"

        # 更新订单状态
        self.orders[order_id]["状态"] = "已分配车辆"

        return f"成功为订单 {order_id} 分配车辆 {vehicle_id}，当前车辆状态已更新"

    # 库存调拨工具
    def transfer_inventory(self, from_warehouse: str, to_warehouse: str, product: str, quantity: int) -> str:
        """在仓库之间调拨库存"""
        if from_warehouse not in self.inventory or to_warehouse not in self.inventory:
            return "错误：源仓库或目标仓库不存在"
        if product not in self.inventory[from_warehouse] or product not in self.inventory[to_warehouse]:
            return "错误：指定商品在某个仓库中不存在"
        if self.inventory[from_warehouse][product] < quantity:
            return "错误：源仓库库存不足"

        # 执行调拨
        self.inventory[from_warehouse][product] -= quantity
        self.inventory[to_warehouse][product] += quantity

        return f"成功从 {from_warehouse} 调拨 {quantity} 个 {product} 到 {to_warehouse}"


# 初始化物流系统
logistics_system = LogisticsSystem()

#使用structureTool，定义工具的参数模型
class InventoryInput(BaseModel):
    warehouse: str = Field(description='仓库名称（如：上海仓）')
    product: str = Field(description='商品名称（如：手机）')

class AssignVehicleInput(BaseModel):
    vehicle_id: str = Field(description='车辆ID（如：货车1）')
    order_id: str = Field(description='订单ID（如：订单1）')

class TransferInventoryInput(BaseModel):
    # 源仓库：必须是已存在的仓库名称（如上海仓、北京仓）
    from_warehouse: str = Field(description="源仓库名称，即库存调出的仓库（如：上海仓、北京仓）")
    # 目标仓库：必须是已存在的仓库名称
    to_warehouse: str = Field(description="目标仓库名称，即库存调入的仓库（如：广州仓、武汉仓）")
    # 商品：明确具体商品名称
    product: str = Field(description="需要调拨的商品名称（如：手机、笔记本电脑）")
    # 数量：必须是正整数，且不超过源仓库的当前库存
    quantity: int = Field(description="调拨的商品数量，必须是正整数（如：20、50），且不能超过源仓库的当前库存")

#定义结构化工具
check_inventory_tool= StructuredTool(
    name="CheckInventory",
    func=logistics_system.check_inventory,
    description="用于查询指定仓库的商品库存。参数：warehouse（仓库名称，如：上海仓），product（商品名称，如：手机）",
    args_schema=InventoryInput
    )
assign_vehicle_tool= StructuredTool(
    name="AssignVehicle",
    func=logistics_system.assign_vehicle,
    description="用于为订单分配车辆。参数：vehicle_id (车辆ID), order_id (订单ID)",
    args_schema=AssignVehicleInput
)
transfer_vehicle_tool= StructuredTool(
    name="TransferVehicle",
    func=logistics_system.transfer_inventory,
    description="用于在仓库之间调拨库存。参数：from_warehouse (源仓库), to_warehouse (目标仓库), product (商品), quantity (数量)",
    args_schema=TransferInventoryInput
)

check_vehicle_status_tool= Tool(
    name="CheckVehicleStatus",
    func=logistics_system.check_vehicle_status,
    description="用于查询指定车辆的状态。参数：vehicle_id (车辆ID，如货车1)"
)

# 定义工具
tools = [check_inventory_tool, assign_vehicle_tool, transfer_vehicle_tool, check_vehicle_status_tool]


planner = load_chat_planner(llm=llm)
executor = load_agent_executor(llm=llm,tools=tools,include_task_in_prompt=False,verbose=True)

# 创建plan-and-execute agent
agent = PlanAndExecute(planner=planner,executor=executor,verbose=True)


# 测试物流管理Agent
def test_logistics_agent():
    print("===== 物流管理智能体测试 =====")

    # 测试1：处理一个新订单
    print("\n----- 测试1：处理订单4（需要25台手机，目的地武汉） -----")
    result = agent.invoke("""
    我需要处理一个新订单：订单4，需要25台手机，目的地是武汉。
    请先检查哪个仓库有足够的库存，然后找到一辆空闲的货车进行分配，
    确保能够按时发货。如果没有足够库存，请考虑从其他仓库调拨。
    """)
    print("处理结果：", result)

    # 测试2：查询订单状态并跟踪
    print("\n----- 测试2：查询所有订单状态并更新订单4的物流信息 -----")
    result = agent.invoke("""
    请查询所有订单的当前状态，特别是订单4的最新情况。
    如果可能，请更新订单4的物流信息，确认预计到达时间。
    """)
    print("处理结果：", result)


if __name__ == "__main__":
    test_logistics_agent()



#1. Plan-and-Execute Agent（规划 - 执行型 Agent）
# 核心逻辑：先将复杂任务拆解为子步骤（规划阶段），再逐个执行子步骤（执行阶段），并可根据执行结果动态调整规划。
# 特点：适合处理多步骤、长流程任务（如物流调度、项目管理），分离 “战略规划” 和 “战术执行”，比 React Agent 更擅长全局统筹。
# 与 React 的区别：React 是 “边想边做”（一步一规划），而 Plan-and-Execute 是 “先想清楚再做”（全局规划后执行）。
# 2. Self-Ask with Search Agent（自问自答 + 搜索型 Agent）
# 核心逻辑：通过 “自问自答” 的方式分解问题，遇到不确定的信息时调用搜索工具（如 Google）获取答案，逐步逼近最终结果。
# 典型场景：需要外部知识支持的问答任务（如 “2024 年奥运会金牌榜前三名是哪些国家？”）。
# 特点：模拟人类思考时 “拆解问题→验证细节” 的过程，依赖外部工具补充实时 / 专业知识。
# 3. Chat Agent（对话型 Agent）
# 核心逻辑：基于聊天模型（如 GPT-3.5/4）构建，以自然对话的方式与用户交互，同时具备工具调用能力。
# 特点：更注重对话流畅性和上下文理解，适合需要多轮交互的场景（如客服、助手类应用）。
# 实现：LangChain 的ChatAgent结合ChatPromptTemplate，支持用自然语言指令引导工具调用。
# 4. Structured Chat Agent（结构化对话 Agent）
# 核心逻辑：在 Chat Agent 基础上，强制工具调用格式为结构化输出（如 JSON），减少解析错误。
# 特点：比普通 Chat Agent 更可靠，适合对工具调用精度要求高的场景（如 API 参数严格的任务）。
# 适用：需要严格遵循格式的工具调用（如数据库查询、API 接口调用）。
# 5. AutoGPT/ReAct+Memory Agent（带长时记忆的 Agent）
# 核心逻辑：在 React 模式基础上增加长期记忆（如向量数据库存储历史交互），能基于历史信息优化决策。
# 特点：具备 “记忆 - 反思 - 迭代” 能力，适合需要长期跟进的任务（如持续客户服务、项目跟踪）。
# 扩展：结合Memory组件（如ConversationBufferMemory）实现上下文记忆，部分实现接近 AutoGPT 的自主迭代逻辑。
# 6. Tool-Use Chain（工具调用链）
# 核心逻辑：虽然属于 Chain 类型，但专注于工具调用，可视为简化版 Agent。通过预设的工具调用流程，按固定步骤调用工具并返回结果。
# 特点：比 Agent 更轻量，适合流程固定的任务（如 “查询天气→生成出行建议”），但缺乏动态决策能力。
# 区别：Agent 可自主决定是否调用工具 / 调用顺序，而 Tool-Use Chain 按预设逻辑执行。
# 7. Hierarchical Agent（分层 Agent）
# 核心逻辑：由多个子 Agent 组成，上层 Agent 负责任务分配，下层 Agent 负责具体执行（如 “经理 Agent” 分配任务给 “仓储 Agent”“运输 Agent”）。
# 特点：适合超复杂系统（如跨国供应链管理），通过分层降低单 Agent 的决策压力。
# 实现：结合AgentExecutor和路由逻辑，将任务分发到对应领域的子 Agent。