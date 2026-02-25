from graphviz import Digraph

def create_yolo11_diagram():
    # 创建有向图
    dot = Digraph('YOLO11_Structure', comment='YOLO11 Network Architecture')

    # 设置整体属性，模仿你提供的图片风格
    dot.attr(rankdir='LR', splines='ortho')  # 从左到右，折线箭头
    # 注意：如果你的系统没有安装 SimHei (黑体)，中文可能会显示乱码
    # Mac系统通常建议使用 'PingFang SC' 或 'Arial Unicode MS'
    dot.attr('node', shape='box', style='rounded,filled', fillcolor='white', fontname='PingFang SC')

    # --- 1. 定义子图：骨干网络 ---
    with dot.subgraph(name='cluster_0') as c:
        c.attr(label='骨干网络 (Backbone)', style='dashed', fontcolor='black')
        c.node('Input', '输入端')
        c.node('Stem', '卷积 (Stem)')
        c.node('Down1', '卷积 (下采样)')
        c.node('C3k2_1', 'C3k2层')
        c.node('Down2', '卷积 (下采样)')
        c.node('C3k2_2', 'C3k2层\n(P3特征)')
        c.node('Down3', '卷积 (下采样)')
        c.node('C3k2_3', 'C3k2层\n(P4特征)')
        c.node('Down4', '卷积 (下采样)')
        c.node('C3k2_4', 'C3k2层\n(P5特征)')
        c.node('SPPF', 'SPPF模块')
        c.node('C2PSA', 'C2PSA层\n(注意力机制)')

        # 骨干网络连接
        c.edge('Input', 'Stem')
        c.edge('Stem', 'Down1')
        c.edge('Down1', 'C3k2_1')
        c.edge('C3k2_1', 'Down2')
        c.edge('Down2', 'C3k2_2')
        c.edge('C3k2_2', 'Down3')
        c.edge('Down3', 'C3k2_3')
        c.edge('C3k2_3', 'Down4')
        c.edge('Down4', 'C3k2_4')
        c.edge('C3k2_4', 'SPPF')
        c.edge('SPPF', 'C2PSA')

    # --- 2. 定义子图：提取层 ---
    with dot.subgraph(name='cluster_1') as c:
        c.attr(label='提取层 (Neck)', style='dashed')

        # 自顶向下路径 (FPN)
        c.node('Up1', '上采样')
        c.node('Concat1', '连接')
        c.node('C3k2_5', 'C3k2层')

        c.node('Up2', '上采样')
        c.node('Concat2', '连接')
        c.node('C3k2_6', 'C3k2层\n(高分辨率)')

        # 自底向上路径 (PAN)
        c.node('Down5', '卷积 (下采样)')
        c.node('Concat3', '连接')
        c.node('C3k2_7', 'C3k2层')

        c.node('Down6', '卷积 (下采样)')
        c.node('Concat4', '连接')
        c.node('C3k2_8', 'C3k2层')

    # --- 3. 定义子图：预测层 ---
    with dot.subgraph(name='cluster_2') as c:
        c.attr(label='预测层 (Head)', style='dashed')
        c.node('Head1', '检测头\n(小目标)')
        c.node('Head2', '检测头\n(中目标)')
        c.node('Head3', '检测头\n(大目标)')

    # --- 跨层连接 (关键部分：已修正 constraint 类型) ---

    # 骨干到Neck的连接 (自顶向下)
    dot.edge('C2PSA', 'Up1')
    dot.edge('Up1', 'Concat1')
    # 【修改点】constraint=False 改为 constraint='false'
    dot.edge('C3k2_3', 'Concat1', constraint='false')  # P4特征连接
    dot.edge('Concat1', 'C3k2_5')

    dot.edge('C3k2_5', 'Up2')
    dot.edge('Up2', 'Concat2')
    # 【修改点】constraint=False 改为 constraint='false'
    dot.edge('C3k2_2', 'Concat2', constraint='false')  # P3特征连接
    dot.edge('Concat2', 'C3k2_6')

    # Neck内部连接 (自底向上)
    dot.edge('C3k2_6', 'Down5')
    dot.edge('Down5', 'Concat3')
    # 【修改点】constraint=False 改为 constraint='false'
    dot.edge('C3k2_5', 'Concat3', constraint='false')  # 融合
    dot.edge('Concat3', 'C3k2_7')

    dot.edge('C3k2_7', 'Down6')
    dot.edge('Down6', 'Concat4')
    # 【修改点】constraint=False 改为 constraint='false'
    dot.edge('C2PSA', 'Concat4', constraint='false')  # 融合深层
    dot.edge('Concat4', 'C3k2_8')

    # 输出到预测层
    dot.edge('C3k2_6', 'Head1')
    dot.edge('C3k2_7', 'Head2')
    dot.edge('C3k2_8', 'Head3')

    # 保存并渲染
    # cleanup=True 会删除生成的源代码文件，只保留图片
    try:
        dot.render('yolo11_structure', view=True, format='png', cleanup=True)
        print("✅ 成功！YOLO11结构图已生成：yolo11_structure.png")
    except Exception as e:
        print(f"❌ 生成失败，请检查 Graphviz 是否正确安装。\n错误详情: {e}")

if __name__ == '__main__':
    create_yolo11_diagram()