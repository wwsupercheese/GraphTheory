import matplotlib.pyplot as plt
import re
import math
import imageio
import numpy as np
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches

# --- КОНФИГУРАЦИЯ СТИЛЕЙ ---
STYLE = {
    'normal_edge': {'color': 'skyblue', 'linewidth': 2, 'alpha': 0.3},
    'matching_edge': {'color': 'orange', 'linewidth': 5, 'alpha': 1.0},
    'path_edge': {'color': 'purple', 'linewidth': 6, 'alpha': 1.0},
    'node_free': {'color': 'white', 'edgecolor': 'black'},
    'node_active': {'color': 'yellow', 'edgecolor': 'black'},
    'node_tree': {'color': 'lightgreen', 'edgecolor': 'black'},
    'node_blossom': {'color': 'red', 'edgecolor': 'black'}
}

def get_legend_elements():
    return [
        Line2D([0], [0], color=STYLE['normal_edge']['color'], lw=2, label='Обычное ребро'),
        Line2D([0], [0], color=STYLE['matching_edge']['color'], lw=4, label='Паросочетание'),
        Line2D([0], [0], color=STYLE['path_edge']['color'], lw=4, label='Путь для инверсии'),
        mpatches.Patch(facecolor=STYLE['node_free']['color'], edgecolor='black', label='Свободная'),
        mpatches.Patch(facecolor=STYLE['node_active']['color'], edgecolor='black', label='Активная'),
        mpatches.Patch(facecolor=STYLE['node_tree']['color'], edgecolor='black', label='В дереве (BFS)'),
        mpatches.Patch(facecolor=STYLE['node_blossom']['color'], edgecolor='black', label='Цветок')
    ]

def plot_graph(ax, nodes, adj, match, parent, current_blossom, active_node, augmenting_path=None):
    pos = {node: (math.cos(2 * math.pi * i / len(nodes)), math.sin(2 * math.pi * i / len(nodes))) for i, node in enumerate(nodes)}
    for u in adj:
        for v in adj[u]:
            if u < v: ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], **STYLE['normal_edge'])
    for u in match:
        if match[u] is not None and u < match[u]:
            ax.plot([pos[u][0], pos[match[u]][0]], [pos[u][1], pos[match[u]][1]], **STYLE['matching_edge'])
    if augmenting_path:
        for u, v in augmenting_path:
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], **STYLE['path_edge'])
    for node in nodes:
        color = STYLE['node_free']['color']
        if current_blossom and current_blossom.get(node, False): color = STYLE['node_blossom']['color']
        elif node == active_node: color = STYLE['node_active']['color']
        elif parent[node] is not None: color = STYLE['node_tree']['color']
        
        ax.scatter([pos[node][0]], [pos[node][1]], color=color, edgecolors='black', s=500, zorder=3)
        ax.text(pos[node][0], pos[node][1], node, ha='center', va='center', fontweight='bold', zorder=4)

def find_max_matching(nodes, adj, debug=False):
    DELAY_NORMAL, DELAY_IMPORTANT = 1000, 2000
    match = {n: None for n in nodes}
    parent = {n: None for n in nodes}
    base = {n: n for n in nodes}
    frames, durations = [], [] 
    
    def save_snapshot(title, current_blossom=None, active_node=None, augmenting_path=None, delay=False):
        if not debug: return
        fig, ax = plt.subplots(figsize=(8, 6))
        plot_graph(ax, nodes, adj, match, parent, current_blossom, active_node, augmenting_path)
        ax.legend(handles=get_legend_elements(), loc='upper left', bbox_to_anchor=(1.05, 1), borderaxespad=0.)
        ax.set_title(title)
        ax.axis('off')
        plt.tight_layout()
        fig.canvas.draw()
        img = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(fig.canvas.get_width_height()[1], fig.canvas.get_width_height()[0], 4)
        frames.append(img)
        durations.append(DELAY_IMPORTANT if delay else DELAY_NORMAL) 
        plt.close(fig)

    def get_lca(a, b):
        used = {n: False for n in nodes}
        while True:
            a = base[a]; used[a] = True
            if match[a] is None: break
            a = parent[match[a]]
        while True:
            b = base[b]
            if used[b]: return b
            b = parent[match[b]]

    def mark_path(v, b, children, blossom_nodes):
        while base[v] != b:
            blossom_nodes[base[v]] = blossom_nodes[base[match[v]]] = True
            parent[v] = children
            children = match[v]
            v = parent[match[v]]

    def find_augmenting_path(root):
        nonlocal parent, base
        parent = {n: None for n in nodes}
        base = {n: n for n in nodes}
        used = {n: False for n in nodes}
        queue = [root]
        used[root] = True
        while queue:
            v = queue.pop(0)
            if debug: save_snapshot(f"Обработка узла {v}", active_node=v)
            for to in adj[v]:
                if base[v] == base[to] or match[v] == to: continue
                if to == root or (match[to] is not None and parent[match[to]] is not None):
                    cur_lca = get_lca(v, to)
                    blossom_nodes = {n: False for n in nodes}
                    mark_path(v, cur_lca, to, blossom_nodes)
                    mark_path(to, cur_lca, v, blossom_nodes)
                    if debug: save_snapshot(f"Цветок найден! База: {cur_lca}", current_blossom=blossom_nodes, delay=True)
                    for i in nodes:
                        if blossom_nodes[base[i]]:
                            base[i] = cur_lca
                            if not used[i]: used[i] = True; queue.append(i)
                    if debug: save_snapshot(f"Цветок сжат", current_blossom=blossom_nodes, delay=True)
                elif parent[to] is None:
                    parent[to] = v
                    if match[to] is None: 
                        if debug: save_snapshot(f"Путь найден! Конец: {to}", active_node=to, delay=True)
                        return to
                    to = match[to]; used[to] = True; queue.append(to)
                    if debug: save_snapshot(f"Узел {to} добавлен в очередь", active_node=to)
        return None

    for v in nodes:
        if match[v] is None:
            if debug: save_snapshot(f"Начало поиска из {v}", active_node=v, delay=True)
            path_end = find_augmenting_path(v)
            if path_end is not None:
                path_edges, curr = [], path_end
                while parent[curr] is not None:
                    prev = parent[curr]
                    path_edges.append(tuple(sorted((curr, prev))))
                    if debug: save_snapshot(f"Восстановление пути", augmenting_path=list(path_edges))
                    curr = prev
                curr = path_end
                while curr is not None and parent[curr] is not None:
                    pv = parent[curr]
                    ppv = match[pv]
                    match[curr] = pv
                    match[pv] = curr
                    if debug: save_snapshot("Инверсия пути", delay=True)
                    curr = ppv
        else:
            if debug: save_snapshot(f"Узел {v} занят, пропуск", active_node=v)
    
    if debug:
        save_snapshot("Финальное состояние", delay=True)
        frames.append(frames[-1])
        durations.append(4000) 
        imageio.mimsave('animation.gif', frames, duration=durations, loop=0)
        print("Анимация сохранена в animation.gif")   
    return [(u, v) for u, v in match.items() if u is not None and v is not None and u < v]

def draw_final_result(nodes, adj, matching, filename="result.png"):
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_graph(ax, nodes, adj, {u:v for u,v in matching}, {n:None for n in nodes}, None, None)
    ax.set_title("Финальное паросочетание")
    ax.axis('off')
    plt.savefig(filename)
    print(f"Финальный результат сохранен в {filename}")
    plt.close(fig)

def parse_dot(filename):
    edges = []
    nodes = set()
    with open(filename, 'r') as f:
        matches = re.findall(r"(\w+)\s*--\s*(\w+)", f.read())
        for u, v in matches:
            edges.append((u, v)); nodes.add(u); nodes.add(v)
    sorted_nodes = sorted(list(nodes), key=int)
    adj = {n: sorted(list(set(sum([[u, v] for u, v in edges if u == n or v == n], [])) - {n}), key=int) for n in nodes}
    return sorted_nodes, edges, adj

if __name__ == "__main__":
    nodes, edges, adj = parse_dot("graph.dot")
    matching = find_max_matching(nodes, adj, debug=True)
    print(f"Паросочетание: {matching}")
    draw_final_result(nodes, adj, matching)