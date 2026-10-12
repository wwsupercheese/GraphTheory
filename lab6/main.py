import os
import re
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches

# Конфигурация стилей
STYLE = {
    'normal_edge': {'color': 'skyblue', 'linewidth': 2.5, 'alpha': 0.8},
    'node_free': {'color': 'white', 'edgecolor': 'black'}
}


# 1. Парсинг
def parse_dot(dot_source):
    """
    Парсит граф из файла .dot или непосредственно из строки.
    Удаляет комментарии и выделяет ребра вида u -- v.
    """
    if os.path.exists(dot_source):
        with open(dot_source, 'r', encoding='utf-8') as f:
            content = f.read()
    else:
        content = dot_source

    # Удаление комментариев // ... и /* ... */
    content = re.sub(r'//.*', '', content)
    content = re.sub(r'/\*.*?\*/', '', content, flags=re.DOTALL)

    edges_raw = re.findall(r"(\w+)\s*--\s*(\w+)", content)
    nodes = set()
    edges = set()

    for u, v in edges_raw:
        if u != v:  # Игнорируем петли
            nodes.add(u)
            nodes.add(v)
            edge = tuple(sorted((u, v), key=lambda x: (int(x) if x.isdigit() else float('inf'), x)))
            edges.add(edge)

    sort_key = lambda x: (int(x) if x.isdigit() else float('inf'), x)
    sorted_nodes = sorted(list(nodes), key=sort_key)
    sorted_edges = sorted(list(edges), key=lambda e: (sort_key(e[0]), sort_key(e[1])))

    adj = {n: [] for n in sorted_nodes}
    for u, v in sorted_edges:
        adj[u].append(v)
        adj[v].append(u)

    for n in adj:
        adj[n].sort(key=sort_key)

    return sorted_nodes, sorted_edges, adj


# 2. Комбинаторная укладка: гамма-алгоритм (Демукрона)
def find_cycle(nodes, adj):
    """Поиск любого простого цикла с помощью DFS."""
    visited = {}
    parent = {}

    def dfs(u, p):
        visited[u] = 1
        parent[u] = p
        for v in adj[u]:
            if v == p:
                continue
            if visited.get(v) == 1:
                # Цикл найден: восстанавливаем путь
                cycle = [v]
                curr = u
                while curr != v:
                    cycle.append(curr)
                    curr = parent[curr]
                return cycle
            elif v not in visited:
                res = dfs(v, u)
                if res:
                    return res
        visited[u] = 2
        return None

    for n in nodes:
        if n not in visited:
            c = dfs(n, None)
            if c:
                return c
    return None

def gamma_planarity_test(nodes, edges, adj):
    """
    Гамма-алгоритм плоской укладки и проверки на планарность.
    Возвращает: (is_planar, faces)
    """
    n = len(nodes)
    m = len(edges)

    # Необходимое условие Эйлера для простых планарных графов
    if n >= 3 and m > 3 * n - 6:
        return False, []

    if n <= 3:
        # Для n <= 3 граф всегда планарен
        cycle = find_cycle(nodes, adj)
        if cycle:
            return True, [cycle, list(reversed(cycle))]
        return True, []

    # 1. Находим начальный цикл H
    cycle = find_cycle(nodes, adj)
    if not cycle:
        # Граф без циклов — это лес (дерево), он всегда планарен
        return True, []

    # Множество уложенных вершин и ребер
    H_nodes = set(cycle)
    H_edges = set()
    k = len(cycle)
    for i in range(k):
        H_edges.add(tuple(sorted((cycle[i], cycle[(i + 1) % k]))))

    # Две начальные грани (внутренняя и внешняя)
    faces = [list(cycle), list(reversed(cycle))]

    # 2. Итеративно укладываем оставшиеся ребра
    while len(H_edges) < len(edges):
        E_rem = [e for e in edges if e not in H_edges]
        if not E_rem:
            break

        # Выделяем сегменты (мосты)
        bridges = []

        # а) Хорды (сегменты из одного ребра между вершинами H)
        for e in E_rem:
            u, v = e
            if u in H_nodes and v in H_nodes:
                bridges.append({
                    'type': 'chord',
                    'edge': e,
                    'attachments': {u, v}
                })

        # б) Связные сегменты из вершин вне H
        remaining_nodes = set(nodes) - H_nodes
        visited_comp = set()

        for v in remaining_nodes:
            if v not in visited_comp:
                cur_comp = set()
                q = [v]
                visited_comp.add(v)
                while q:
                    curr = q.pop(0)
                    cur_comp.add(curr)
                    for nbr in adj[curr]:
                        if nbr in remaining_nodes and nbr not in visited_comp:
                            if tuple(sorted((curr, nbr))) in E_rem:
                                visited_comp.add(nbr)
                                q.append(nbr)

                # Находим контактные вершины и ребра сегмента
                attachments = set()
                b_edges = set()
                for c_node in cur_comp:
                    for nbr in adj[c_node]:
                        e = tuple(sorted((c_node, nbr)))
                        if e in E_rem:
                            b_edges.add(e)
                            if nbr in H_nodes:
                                attachments.add(nbr)

                bridges.append({
                    'type': 'component',
                    'nodes': cur_comp,
                    'edges': b_edges,
                    'attachments': attachments
                })

        # 3. Для каждого сегмента определяем допустимые грани
        for b in bridges:
            att = b['attachments']
            adm = []
            for f_idx, f in enumerate(faces):
                if att.issubset(set(f)):
                    adm.append(f_idx)
            b['adm'] = adm
            # Если хотя бы один сегмент не помещается ни в одну грань — граф не планарен!
            if len(adm) == 0:
                return False, []

        # 4. Выбор сегмента (в первую очередь с ровно одной допустимой гранью)
        chosen_b = None
        for b in bridges:
            if len(b['adm']) == 1:
                chosen_b = b
                break
        if chosen_b is None:
            chosen_b = bridges[0]

        target_face_idx = chosen_b['adm'][0]
        target_face = faces[target_face_idx]

        # 5. Поиск альфа-цепи в выбранном сегменте
        if chosen_b['type'] == 'chord':
            u, v = chosen_b['edge']
            alpha_path = [u, v]
        else:
            att_list = list(chosen_b['attachments'])
            start_u = att_list[0]
            # BFS поиск пути от start_u до любой другой контактной вершины
            q = []
            visited = set()
            for nbr in adj[start_u]:
                if nbr in chosen_b['nodes'] and tuple(sorted((start_u, nbr))) in chosen_b['edges']:
                    q.append((nbr, [start_u, nbr]))
                    visited.add(nbr)

            alpha_path = None
            while q:
                curr, path = q.pop(0)
                # Проверка: пришли ли к другой контактной вершине
                found = False
                for nbr in adj[curr]:
                    if nbr in chosen_b['attachments'] and nbr != start_u:
                        if tuple(sorted((curr, nbr))) in chosen_b['edges']:
                            alpha_path = path + [nbr]
                            found = True
                            break
                if found:
                    break
                for nbr in adj[curr]:
                    if nbr in chosen_b['nodes'] and nbr not in visited:
                        if tuple(sorted((curr, nbr))) in chosen_b['edges']:
                            visited.add(nbr)
                            q.append((nbr, path + [nbr]))

        # 6. Разбиение грани target_face цепью alpha_path
        p0 = alpha_path[0]
        pr = alpha_path[-1]
        m_len = len(target_face)
        idx0 = target_face.index(p0)
        idxr = target_face.index(pr)

        arc1 = []
        curr = idx0
        while True:
            arc1.append(target_face[curr])
            if curr == idxr:
                break
            curr = (curr + 1) % m_len

        arc2 = []
        curr = idxr
        while True:
            arc2.append(target_face[curr])
            if curr == idx0:
                break
            curr = (curr + 1) % m_len

        p_inner = alpha_path[1:-1]
        new_face1 = arc1 + list(reversed(p_inner))
        new_face2 = arc2 + p_inner

        faces.pop(target_face_idx)
        faces.append(new_face1)
        faces.append(new_face2)

        for i in range(len(alpha_path) - 1):
            H_edges.add(tuple(sorted((alpha_path[i], alpha_path[i + 1]))))
        H_nodes.update(alpha_path)

    return True, faces


# 3. Геометрическая укладка: Мметод Татта (барицентрический)
def tutte_embedding(nodes, adj, faces):
    """
    Строит плоское прямолинейное вложение Татта:
    - Выбирает грань максимальной длины как внешнюю.
    - Фиксирует её вершины в виде правильного выпуклого многоугольника.
    - Внутренние вершины находит решением системы линейных уравнений Пуассона-Лапласа.
    """
    if not faces:
        # Для графов без циклов (деревья) - радиальная укладка
        pos = {node: (math.cos(2 * math.pi * i / len(nodes)),
                      math.sin(2 * math.pi * i / len(nodes)))
               for i, node in enumerate(nodes)}
        return pos

    # В качестве внешней грани выбираем грань максимального периметра
    outer_face = max(faces, key=len)
    k = len(outer_face)

    pos = {}
    for i, v in enumerate(outer_face):
        theta = 2 * math.pi * i / k
        pos[v] = np.array([math.cos(theta), math.sin(theta)])

    inner_nodes = [v for v in nodes if v not in pos]
    if not inner_nodes:
        return {v: (float(p[0]), float(p[1])) for v, p in pos.items()}

    # Для исключения вырождения триангулируем внутренние грани виртуальными ребрами
    adj_tutte = {u: set(adj[u]) for u in nodes}
    for f in faces:
        if f != outer_face and len(f) > 3:
            for i in range(2, len(f) - 1):
                adj_tutte[f[0]].add(f[i])
                adj_tutte[f[i]].add(f[0])

    n_in = len(inner_nodes)
    node_to_idx = {v: i for i, v in enumerate(inner_nodes)}

    A = np.zeros((n_in, n_in))
    bx = np.zeros(n_in)
    by = np.zeros(n_in)

    for i, v in enumerate(inner_nodes):
        deg = len(adj_tutte[v])
        A[i, i] = deg
        for nbr in adj_tutte[v]:
            if nbr in node_to_idx:
                A[i, node_to_idx[nbr]] -= 1.0
            else:
                bx[i] += pos[nbr][0]
                by[i] += pos[nbr][1]

    # Решение линейной системы: x = A^(-1) * bx, y = A^(-1) * by
    x_sol = np.linalg.solve(A, bx)
    y_sol = np.linalg.solve(A, by)

    for i, v in enumerate(inner_nodes):
        pos[v] = np.array([x_sol[i], y_sol[i]])

    return {v: (float(p[0]), float(p[1])) for v, p in pos.items()}


# 4. Отрисовка и сохранение
def draw_and_save_graph(nodes, edges, pos, title, filename):
    fig, ax = plt.subplots(figsize=(8, 7))

    # Отрисовка рёбер
    for u, v in edges:
        p1, p2 = pos[u], pos[v]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                color=STYLE['normal_edge']['color'],
                linewidth=STYLE['normal_edge']['linewidth'],
                alpha=STYLE['normal_edge']['alpha'],
                zorder=2)

    # Отрисовка вершин
    for node in nodes:
        p = pos[node]
        ax.scatter([p[0]], [p[1]],
                   color=STYLE['node_free']['color'],
                   edgecolors=STYLE['node_free']['edgecolor'],
                   s=650, linewidth=2, zorder=3)
        ax.text(p[0], p[1], str(node), ha='center', va='center',
                fontweight='bold', fontsize=11, zorder=4)

    # Коррекция отступов
    xs = [pos[n][0] for n in nodes]
    ys = [pos[n][1] for n in nodes]
    margin = 0.25
    ax.set_xlim(min(xs) - margin, max(xs) + margin)
    ax.set_ylim(min(ys) - margin, max(ys) + margin)

    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_aspect('equal')
    ax.axis('off')
    plt.tight_layout()

    plt.savefig(filename, dpi=300)
    plt.close(fig)
    print(f"Изображение успешно сохранено в '{filename}'")


if __name__ == "__main__":
    dot_file = "graph.dot"
    if not os.path.exists(dot_file):
        print(f"Не найден файл graph.dot")
        exit(1)

    nodes, edges, adj = parse_dot(dot_file)
    print(f"Загружен граф: {len(nodes)} вершин, {len(edges)} рёбер.")

    # 1. Проверка планарности комбинаторным гамма-алгоритмом
    is_planar, faces = gamma_planarity_test(nodes, edges, adj)
    print(f"Результат проверки: граф {'планарный' if is_planar else 'не планарный'}")

    # Исходная круговая укладка
    pos_original = {node: (math.cos(2 * math.pi * i / len(nodes)),
                           math.sin(2 * math.pi * i / len(nodes)))
                    for i, node in enumerate(nodes)}

    orig_filename = "original.png"
    planar_filename = "planar.png"

    # Обработка файла плоской укладки:
    # "для плоского сперва удалить существующий и потом только если нужно создать новый"
    if os.path.exists(planar_filename):
        os.remove(planar_filename)
        print(f"Старый файл '{planar_filename}' удален.")

    # Для оригинального файла — просто заменяем
    orig_title = "граф планарный" if is_planar else "граф не планарный"
    draw_and_save_graph(nodes, edges, pos_original, orig_title, orig_filename)

    # Если граф планарен — выполняем геометрическую укладку Татта
    if is_planar:
        pos_planar = tutte_embedding(nodes, adj, faces)
        draw_and_save_graph(nodes, edges, pos_planar, "Плоская укладка графа (вложение Татта)", planar_filename)
    else:
        print(f"Файл '{planar_filename}' не создан, так как граф не является планарным.")