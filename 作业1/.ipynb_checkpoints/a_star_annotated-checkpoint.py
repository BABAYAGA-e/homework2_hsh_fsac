"""
作业1：A* 路径规划算法 - 注释
来源：AtsushiSakai/PythonRobotics
路径：PythonRobotics/PathPlanning/AStar/a_star.py
作者：Atsushi Sakai (@Atsushi_twi), Nikos Kanargias (nkana@tee.gr)
链接：https://github.com/AtsushiSakai/PythonRobotics



【A* 算法原理】

A*是一种启发式搜索算法，用于在加权图中找最短路径。

公式：f(n) = g(n) + h(n)
  - g(n)：从起点到节点 n 的实际代价
  - h(n)：从节点 n 到终点的估计代价
  - f(n)：节点 n 的总代价估计

A* 的工作流程：
1. 维护两个集合：
   - open_set：待探索的节点（边界）
   - closed_set：已探索的节点（内部）
2. 从 open_set 取出 f(n) 最小的节点扩展
3. 把邻居加入 open_set或更新已有节点
4. 把自己移到 closed_set
5. 重复流程直至终点

【文件依赖】
math、matplotlib.pyplot

【全局变量】
- show_animation：是否显示搜索过程
"""

import math
import matplotlib.pyplot as plt

# 是否显示动画
show_animation = True


class AStarPlanner:
    """
    A* 路径规划器主类

    职责：
    1. 构造时：根据障碍物列表生成离散网格地图
    2. planning() 方法：在网格上跑 A* 算法找最短路径

    - self.resolution：网格分辨率
    - self.rr：机器人半径
    - self.min_x/y, max_x/y：地图边界
    - self.obstacle_map：二维布尔数组，True 表示障碍物
    - self.x_width, y_width：在 x/y 方向的格子数
    - self.motion：运动模型
    """

    def __init__(self, ox, oy, resolution, rr):
        """
        初始化网格地图

        输入
        ox: 障碍物 x 坐标列表 
        oy: 障碍物 y 坐标列表 
        resolution: 网格分辨率，决定地图精度
        rr: 机器人半径，用于安全膨胀

        流程
        1. 保存基本参数
        2. 获取 8 邻接的运动模型
        3. 根据障碍物生成网格地图
        """
        self.resolution = resolution
        self.rr = rr
        self.min_x, self.min_y = 0, 0
        self.max_x, self.max_y = 0, 0
        self.obstacle_map = None
        self.x_width, self.y_width = 0, 0
        self.motion = self.get_motion_model()
        self.calc_obstacle_map(ox, oy)

    class Node:
        """
        网格中的一个节点（网格索引）

        【属性】
        - x, y：网格索引（int）
        - cost：从起点到本节点的累积代价 g(n)
        - parent_index：父节点在 closed_set 中的索引
        """
        def __init__(self, x, y, cost, parent_index):
            self.x = x  # 网格索引（不是物理坐标）
            self.y = y
            self.cost = cost
            self.parent_index = parent_index

        def __str__(self):
            # 调试用，打印节点信息
            return str(self.x) + "," + str(self.y) + "," + str(
                self.cost) + "," + str(self.parent_index)

    def planning(self, sx, sy, gx, gy):
        """
        A* 主搜索函数

        输入：
            sx, sy: 起点物理坐标 
            gx, gy: 终点物理坐标 
        输出：
            rx, ry: 最终路径的 x/y 坐标列表

        流程
        1. 把起点和终点的物理坐标转成网格索引，包装成 Node 对象
        2. 初始化 open_set 和 closed_set 
           - key 是网格索引（int）
           - value 是 Node 对象
        3. 把起点放入 open_set
        4. 进入主循环：
           a. 如果 open_set 空 → 跳出
           b. 从 open_set 取出 f(n) = cost + heuristic 最小的节点 current
           c. 如果 current 是终点 → success
           d. 把 current 从 open_set 移到 closed_set
           e. 对 current 的 8 个邻居：
              - 如果非法→ 跳过
              - 已经在 closed_set → 跳过
              - 不在 open_set → 加入 open_set
              - 在 open_set 且新路径更短 → 更新
        5. 回溯：从终点沿 parent_index 链回到起点，得到完整路径

        关键变量
        - open_set：从 {起点} 开始，不断增减，终态可能为空或被清空
        - closed_set：从 {} 开始，不断增加
        - current：每次迭代变成 f 值最小的节点
        - goal_node：只在最后被赋予 cost 和 parent_index

        依赖函数
        - self.calc_xy_index(pos, min_pos)：坐标 → 索引
        - self.calc_grid_index(node)：节点 → 一维 key
        - self.calc_heuristic(n1, n2)：启发函数
        - self.verify_node(node)：检查节点合法性
        - self.calc_final_path(...)：回溯生成路径
        """

        # === 步骤1：创建起点和终点节点 ===
        # 把物理坐标转成网格索引，cost=0，parent_index=-1（无父）
        start_node = self.Node(self.calc_xy_index(sx, self.min_x),
                               self.calc_xy_index(sy, self.min_y), 0.0, -1)
        goal_node = self.Node(self.calc_xy_index(gx, self.min_x),
                              self.calc_xy_index(gy, self.min_y), 0.0, -1)

        # === 步骤2：初始化两个集合 ===
        open_set, closed_set = dict(), dict()
        # 把起点加入 open_set，key 是网格的一维索引
        open_set[self.calc_grid_index(start_node)] = start_node

        # === 步骤3：主循环 ===
        while True:
            # 边界情况：找不到路径
            if len(open_set) == 0:
                print("Open set is empty..")
                break

            # 【核心】找 open_set 中 f(n) = g(n) + h(n) 最小的节点
            # min() 的 key 参数是个 lambda 函数，告诉 min "按什么排序"
            # o 是字典的 key（网格索引），open_set[o] 是对应的 Node
            # open_set[o].cost 是 g(n)，self.calc_heuristic(...) 是 h(n)
            c_id = min(
                open_set,
                key=lambda o: open_set[o].cost + self.calc_heuristic(goal_node,
                                                                     open_set[
                                                                         o]))
            current = open_set[c_id]

            # === 可视化：在当前节点位置画一个青色叉 ===
            if show_animation:  # pragma: no cover
                plt.plot(self.calc_grid_position(current.x, self.min_x),
                         self.calc_grid_position(current.y, self.min_y), "xc")
                # 按 ESC 键退出动画
                plt.gcf().canvas.mpl_connect('key_release_event',
                                             lambda event: [exit(
                                                 0) if event.key == 'escape' else None])
                # 每探索 10 个节点暂停一下，方便看动画
                if len(closed_set.keys()) % 10 == 0:
                    plt.pause(0.001)

            # === 检查是否到达终点 ===
            if current.x == goal_node.x and current.y == goal_node.y:
                print("Find goal")
                # 把 current 的信息复制给 goal_node（为了回溯）
                goal_node.parent_index = current.parent_index
                goal_node.cost = current.cost
                break

            # === 把 current 从 open_set 移到 closed_set ===
            del open_set[c_id]
            closed_set[c_id] = current

            # === 扩展 current 的所有邻居 ===
            for i, _ in enumerate(self.motion):
                # 创建邻居节点
                # motion[i] = [dx, dy, cost]
                # 新节点位置 = 当前位置 + (dx, dy)，新代价 = 当前代价 + 移动代价
                node = self.Node(current.x + self.motion[i][0],
                                 current.y + self.motion[i][1],
                                 current.cost + self.motion[i][2], c_id)
                n_id = self.calc_grid_index(node)

                # 跳过非法节点（出界或撞障碍）
                if not self.verify_node(node):
                    continue

                # 跳过已经探索过的节点
                if n_id in closed_set:
                    continue

                # 加入 open_set 或更新已有节点
                if n_id not in open_set:
                    open_set[n_id] = node  # 发现新节点
                else:
                    # 已经在 open_set 里，比较代价：新路径如果更短则更新
                    if open_set[n_id].cost > node.cost:
                        open_set[n_id] = node

        # === 步骤4：回溯生成路径 ===
        rx, ry = self.calc_final_path(goal_node, closed_set)

        return rx, ry

    def calc_final_path(self, goal_node, closed_set):
        """
        从终点沿 parent_index 链回溯到起点以生成完整路径

        流程
        1. 把终点的物理坐标加入路径list
        2. 从终点的父节点开始回溯：
           - 取出父节点
           - 把物理坐标加入路径
           - 继续找父节点
        3. 直到父节点是 -1，结束

        返回
        rx, ry：路径的 x/y 坐标列表
        """
        # 把终点先放入路径
        rx, ry = [self.calc_grid_position(goal_node.x, self.min_x)], [
            self.calc_grid_position(goal_node.y, self.min_y)]
        parent_index = goal_node.parent_index

        # 沿 parent_index 链回溯
        while parent_index != -1:
            n = closed_set[parent_index]
            rx.append(self.calc_grid_position(n.x, self.min_x))
            ry.append(self.calc_grid_position(n.y, self.min_y))
            parent_index = n.parent_index

        return rx, ry

    @staticmethod
    def calc_heuristic(n1, n2):
        """
        启发函数 h(n)：估计两节点之间的代价

        实现：
        用欧氏距离（直线距离）：sqrt((x1-x2)² + (y1-y2)²)
        math.hypot(a, b) 等价于 sqrt(a² + b²)

        参数：
        w：启发权重
        """
        w = 1.0  # 启发权重
        d = w * math.hypot(n1.x - n2.x, n1.y - n2.y)
        return d

    def calc_grid_position(self, index, min_position):
        """
        索引 → 坐标
        """
        pos = index * self.resolution + min_position
        return pos

    def calc_xy_index(self, position, min_pos):
        """
        坐标 → 索引
        """
        return round((position - min_pos) / self.resolution)

    def calc_grid_index(self, node):
        """
        把网格坐标 (x, y) 压成 1D 索引
        公式：index = y * width + x
        """
        return (node.y - self.min_y) * self.x_width + (node.x - self.min_x)

    def verify_node(self, node):
        """
        检查节点是否合法：
        1. 出界
        2. 撞障碍
        """
        px = self.calc_grid_position(node.x, self.min_x)
        py = self.calc_grid_position(node.y, self.min_y)

        # 检查是否出界
        if px < self.min_x:
            return False
        elif py < self.min_y:
            return False
        elif px >= self.max_x:
            return False
        elif py >= self.max_y:
            return False

        # 检查是否在障碍物上
        if self.obstacle_map[node.x][node.y]:
            return False

        return True

    def calc_obstacle_map(self, ox, oy):
        """
        生成离散网格的障碍物地图

        流程
        1. 计算地图边界（取所有坐标的 min/max）
        2. 计算宽高
        3. 遍历每个网格，检查是否离障碍物在r内
           - 是 → 记为障碍
           - 否 → 记为可通行
        """
        self.min_x = round(min(ox))
        self.min_y = round(min(oy))
        self.max_x = round(max(ox))
        self.max_y = round(max(oy))
        print("min_x:", self.min_x)
        print("min_y:", self.min_y)
        print("max_x:", self.max_x)
        print("max_y:", self.max_y)

        self.x_width = round((self.max_x - self.min_x) / self.resolution)
        self.y_width = round((self.max_y - self.min_y) / self.resolution)
        print("x_width:", self.x_width)
        print("y_width:", self.y_width)

        # 初始化为全 False（可通行）
        self.obstacle_map = [[False for _ in range(self.y_width)]
                             for _ in range(self.x_width)]
        # 三重循环：每个网格 vs 每个障碍物
        for ix in range(self.x_width):
            x = self.calc_grid_position(ix, self.min_x)
            for iy in range(self.y_width):
                y = self.calc_grid_position(iy, self.min_y)
                for iox, ioy in zip(ox, oy):
                    d = math.hypot(iox - x, ioy - y)
                    if d <= self.rr:
                        self.obstacle_map[ix][iy] = True
                        break  # 已确认是障碍，不用再查其他障碍物

    @staticmethod
    def get_motion_model():
        """
        机器人的运动模型

        格式：[dx, dy, cost]
        - dx, dy：x 和 y 方向的移动量
        - cost：移动代价
        """
        # dx, dy, cost
        motion = [[1, 0, 1],                     # 右
                  [0, 1, 1],                     # 上
                  [-1, 0, 1],                    # 左
                  [0, -1, 1],                    # 下
                  [-1, -1, math.sqrt(2)],        # 左下
                  [-1, 1, math.sqrt(2)],         # 左上
                  [1, -1, math.sqrt(2)],         # 右下
                  [1, 1, math.sqrt(2)]]          # 右上

        return motion


def main():
    """
    主函数
    """
    print(__file__ + " start!!")

    # === 起点和终点 ===
    sx = 10.0
    sy = 10.0
    gx = 50.0
    gy = 50.0
    grid_size = 2.0       # 网格分辨率
    robot_radius = 1.0    # 机器人半径

    # === 构造障碍物 ===
    ox, oy = [], []
    # 下边界
    for i in range(-10, 60):
        ox.append(i)
        oy.append(-10.0)
    # 右边界
    for i in range(-10, 60):
        ox.append(60.0)
        oy.append(i)
    # 上边界
    for i in range(-10, 61):
        ox.append(i)
        oy.append(60.0)
    # 左边界
    for i in range(-10, 61):
        ox.append(-10.0)
        oy.append(i)
    # 中间墙1：x=20，从 y=-10 到 y=40
    for i in range(-10, 40):
        ox.append(20.0)
        oy.append(i)
    # 中间墙2：x=40，从 y=60 到 y=20
    for i in range(0, 40):
        ox.append(40.0)
        oy.append(60.0 - i)

    # === 画初始地图 ===
    if show_animation:  # pragma: no cover
        plt.plot(ox, oy, ".k")        # 障碍物用黑点
        plt.plot(sx, sy, "og")        # 起点用绿圆
        plt.plot(gx, gy, "xb")        # 终点用蓝叉
        plt.grid(True)
        plt.axis("equal")

    # === 创建 A* 规划器并跑 ===
    a_star = AStarPlanner(ox, oy, grid_size, robot_radius)
    rx, ry = a_star.planning(sx, sy, gx, gy)

    # === 画最终路径 ===
    if show_animation:  # pragma: no cover
        plt.plot(rx, ry, "-r")        # 路径用红线
        plt.pause(0.001)
        plt.show()


if __name__ == '__main__':
    main()
