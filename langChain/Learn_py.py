#
# class MyPromptTemplate():
#     def __init__(self, prompt_template, prompt_variables):
#         self.prompt_template = prompt_template
#         self.prompt_variables = prompt_variables
#     def format(self,**kwargs):
#         for var in self.prompt_variables:
#             if var not in kwargs:
#                 raise ValueError(f"{var} is not required")
#         return self.prompt_template.format(**kwargs)
#
# promat = MyPromptTemplate(
#     prompt_template="用{lauguage}翻译:{text}",
#     prompt_variables=['lauguage', 'text']
# )
#
# result = promat.format(lauguage='英语',text = '我爱你')
# print(result)
#
#


from typing import Dict, List, Any, Optional
import random  # 模拟工具返回结果

# 1. 定义工具：天气查询API（模拟）
class WeatherTool:
    @staticmethod
    def query(city: str) -> Dict[str, Any]:
        """查询指定城市的天气，返回气温和天气状况"""
        # 模拟返回结果（实际中会调用真实API）
        return {
            "city": city,
            "temperature": random.randint(10, 35),  # 随机气温10-35℃
            "condition": random.choice(["晴", "阴", "雨"])
        }

# 2. 定义思考过程的记录结构
class Thought:
    def __init__(self, content: str):
        self.content = content  # 思考内容（如“我需要先查天气”）

# 3. 定义行动结构（工具调用或最终输出）
class Action:
    def __init__(self, action_type: str, content: Any):
        """
        :param action_type: 行动类型，"tool_call"表示调用工具，"finish"表示任务完成
        :param content: 行动内容，tool_call时为工具参数，finish时为最终结果
        """
        self.action_type = action_type
        self.content = content


class WeatherAgent:
    def __init__(self, max_iterations: int = 3):
        self.max_iterations = max_iterations  # 最大迭代次数（防止无限循环）
        self.iteration = 0  # 当前迭代次数
        self.context = {  # 上下文：存储观察到的信息和历史记录
            "task": "",
            "history": [],  # 格式：[{"thought": 思考内容, "action": 行动, "observation": 观察结果},]
            "weather_info": None  # 存储天气查询结果
        }
        self.tools = {  # 注册可用工具
            "weather_query": WeatherTool.query
        }

    def _observe(self, action_result: Optional[Any]) -> None:
        """观察阶段：处理行动结果，更新上下文"""
        if action_result is None:
            # 首次迭代：观察到的是用户输入的任务
            return
        # 非首次迭代：观察到的是工具返回结果（如天气信息）
        self.context["weather_info"] = action_result
        # 将观察结果存入历史
        self.context["history"][-1]["observation"] = action_result

    def _think(self) -> Thought:
        """思考阶段：基于当前上下文推理下一步该做什么"""
        task = self.context["task"]
        weather_info = self.context["weather_info"]

        # 推理逻辑：
        # - 若未查询天气，则决定调用天气工具
        # - 若已查询天气，则根据气温推荐穿搭
        if weather_info is None:
            return Thought(content=f"任务是{task}，我需要先查询{task.split('的')[0]}的天气，所以调用天气查询工具。")
        else:
            temp = weather_info["temperature"]
            condition = weather_info["condition"]
            outfit = self._get_outfit(temp, condition)  # 生成穿搭建议
            return Thought(
                content=f"已获取天气：{weather_info}，根据气温{temp}℃和{condition}，推荐穿搭：{outfit}，任务完成。")

    def _act(self, thought: Thought) -> Action:
        """行动阶段：根据思考结果执行行动（调用工具或输出结果）"""
        weather_info = self.context["weather_info"]
        if weather_info is None:
            # 未查询天气：调用天气工具
            city = self.context["task"].split("的")[0]  # 从任务中提取城市（如“北京的天气”→“北京”）
            return Action(
                action_type="tool_call",
                content={"tool_name": "weather_query", "params": {"city": city}}
            )
        else:
            # 已查询天气：输出最终结果
            outfit = self._get_outfit(weather_info["temperature"], weather_info["condition"])
            return Action(
                action_type="finish",
                content=f"{weather_info['city']}今日{weather_info['condition']}，气温{weather_info['temperature']}℃，推荐穿搭：{outfit}"
            )

    def _get_outfit(self, temp: int, condition: str) -> str:
        """根据气温和天气状况生成穿搭建议（辅助方法）"""
        if temp >= 25:
            base = "短袖+短裤/裙子"
        elif 15 <= temp < 25:
            base = "长袖T恤+长裤"
        else:
            base = "毛衣+外套"
        return base + ("，带雨伞" if condition == "雨" else "")

    def _should_continue(self, action: Action) -> bool:
        """判断是否继续迭代（终止条件）"""
        self.iteration += 1
        # 若行动是完成任务，或达到最大迭代次数，终止
        if action.action_type == "finish" or self.iteration >= self.max_iterations:
            return False
        return True

    def run(self, task: str) -> str:
        """启动Agent：执行“观察-思考-行动”循环"""
        self.context["task"] = task
        action_result = None  # 首次迭代无行动结果

        while True:
            print(f"\n===== 第{self.iteration + 1}次迭代 =====")

            # 1. 观察：处理上一轮行动结果，更新上下文
            self._observe(action_result)

            # 2. 思考：基于当前观察推理
            thought = self._think()
            print(f"思考：{thought.content}")

            # 3. 行动：根据思考结果执行
            action = self._act(thought)
            print(f"行动：{action.action_type} → {action.content}")

            # 记录本次思考和行动（待观察结果填充）
            self.context["history"].append({
                "thought": thought.content,
                "action": action.content,
                "observation": None
            })

            # 判断是否继续迭代
            if not self._should_continue(action):
                # 若终止，返回最终结果
                return action.content if action.action_type == "finish" else "任务未完成（已达最大迭代次数）"

            # 执行工具调用，获取下一轮观察结果
            tool_name = action.content["tool_name"]
            tool_params = action.content["params"]
            action_result = self.tools[tool_name](**tool_params)  # 调用工具




if __name__ == "__main__":
    agent = WeatherAgent(max_iterations=3)
    result = agent.run("上海的天气，推荐适合的穿搭")
    print("\n===== 最终结果 =====")
    print(result)