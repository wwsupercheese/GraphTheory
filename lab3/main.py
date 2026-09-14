import matplotlib.pyplot as plt
import os
import sys

class TreeConstructionError(Exception):
    pass

class Node:
    def __init__(self, name):
        self.name = name
        self.children = []

def build_tree_from_code(code):
    root = Node("N1")
    stack = [] # Стек хранит предков (кроме корня)
    current = root
    node_counter = 2
    
    for i, bit in enumerate(code):
        if bit == '0':
            # Спускаемся
            new_node = Node(f"N{node_counter}")
            node_counter += 1
            current.children.append(new_node)
            stack.append(current) # Сохраняем родителя
            current = new_node
        elif bit == '1':
            # Поднимаемся
            if not stack:
                raise TreeConstructionError(f"Ошибка на позиции {i}: попытка подняться выше корня.")
            current = stack.pop()
        else:
            raise TreeConstructionError(f"Ошибка на позиции {i}: недопустимый символ '{bit}'.")
            
    # После цикла стек должен быть пустым (все ветки закрыты)
    if stack:
        raise TreeConstructionError("Ошибка: код закончился, но остались незакрытые ветки (не хватает '1').")
        
    return root

def export_to_dot(root):
    dot_lines = ["digraph Tree {"]
    def traverse(node):
        for child in node.children:
            dot_lines.append(f'  "{node.name}" -> "{child.name}";')
            traverse(child)
    traverse(root)
    dot_lines.append("}")
    return "\n".join(dot_lines)

# Функция визуализации
def show_graph(root, save_path=None, code=None):
    pos = {}
    
    def assign_positions(node, depth, x_min, x_max):
        x = (x_min + x_max) / 2
        pos[node.name] = (x, -depth)
        num_children = len(node.children)
        if num_children > 0:
            width = (x_max - x_min) / num_children
            for i, child in enumerate(node.children):
                assign_positions(child, depth + 1, x_min + i * width, x_min + (i + 1) * width)

    assign_positions(root, 0, 0, 10)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    if code: 
        plt.title(code)

    def draw_recursive(node):
        x, y = pos[node.name]
        for child in node.children:
            cx, cy = pos[child.name]
            ax.plot([x, cx], [y, cy], 'k-', zorder=1)
            draw_recursive(child)
        
        circle = plt.Circle((x, y), 0.3, color='skyblue', zorder=2)
        ax.add_patch(circle)
        ax.text(x, y, node.name, ha='center', va='center', fontsize=9, fontweight='bold')

    draw_recursive(root)
    ax.set_aspect('equal')
    ax.axis('off')
    
    if save_path:
        plt.savefig(save_path)
        plt.close(fig)
    else:
        plt.show()

if __name__ == "__main__":

    input_file = "codes.txt" # Файл с кодами
    output_base_dir = "graphs" # Папка с восстановленными графами
    
    if not os.path.exists(input_file):
        print(f"Ошибка: Файл '{input_file}' не найден.")
        sys.exit(1)

    # Создаем папку если её нет
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)

    with open(input_file, 'r') as f:
        for idx, line in enumerate(f):
            code = line.strip()
            if not code: continue # Пропускаем пустые строки
            
            print(f"Обработка графа {idx}: {code}")
            
            # Создаем папку графа
            graph_dir = os.path.join(output_base_dir, f"graph_{idx}")
            os.makedirs(graph_dir, exist_ok=True)
            
            # Строим дерево
            tree = build_tree_from_code(code)
            
            # Сохраняем DOT
            dot_content = export_to_dot(tree)
            with open(os.path.join(graph_dir, "graph.dot"), "w") as dot_f:
                dot_f.write(dot_content)
                
            # Сохраняем картинку
            image_path = os.path.join(graph_dir, "graph.png")
            show_graph(tree, save_path=image_path, code=code)
            
            print(f"  -> Сохранено в {graph_dir}")