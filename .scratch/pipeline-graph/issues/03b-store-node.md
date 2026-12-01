# Ticket 03b: thêm node "Kho cụm" (`PlumeState._clusters`) vào graph pipeline

Skill: không (đây là patch một script build tĩnh, không refactor)

Repo: `/Users/huynguyen/projects/bevfusion-spray-pilot`, nhánh hiện tại là `nuscenes-train`,
HEAD `af67bb7`. **Không commit.**

---

## 1. Bối cảnh — số đo thật, PM đo trên máy này trước khi viết brief

`docs/pipeline-map.md` vừa được PM thêm mục **`## 3d. Kho cụm — "global vector"`** (nằm giữa
`## 3c` và `## 5.`). Đây là nguồn sự thật về nội dung; đọc nó trước khi sửa script.

Paper (Linnhoff 2022, Fig. 2) có hai khối `Append global vector` và `Globally aggregated
clusters`. Trong repo cả hai là **một** đối tượng: `PlumeState._clusters`, khai báo ở
`spray/plume_state.py:293` trong `__init__` (span `291-300`).

Graph hiện tại **không có node nào** cho đối tượng này. Nó chỉ có các hàm chạm vào kho
(`spawn`, `advance`, `prune`, `select_alive`), nên nhìn graph không thấy bước lưu kho tồn tại.

Baseline đã đo (dùng `/opt/anaconda3/bin/python`, **không** dùng `python` trần — venv Hermes
không có pytest):

```
python -m pytest -q          -> 207 passed in 33s
python scripts/build_pipeline_graph.py
  -> EXTRACT_OK 3/3 random samples verbatim
  -> nodes=27 edges=24
  -> groups: data=7, entry=1, cycle=7, drift=3, raycast=7, output=2
```

Sau khi làm xong ticket này, kỳ vọng: **nodes=28, edges=29**, groups thêm
`store=1`.

**Lưu ý baseline:** bản `docs/pipeline-graph.json` đang có trên đĩa đã được PM build lại ngay
trước ticket này, nên nó đã **bỏ** edge chết `PlumeTransform.__call__ → load_beam_table`
(commit `af67bb7` chuyển `load_beam_table()` vào `__init__`, dòng 79). Đừng "khôi phục" edge đó.
Số `edges=24` ở trên là baseline đã đúng.

---

## 2. Việc phải làm

### Bước 1 — thêm nhóm mới vào `GROUPS`

File `scripts/build_pipeline_graph.py`, hằng `GROUPS` (dòng 33-52).

Chèn **sau** nhóm `"drift"` và **trước** nhóm `"raycast"`. Vị trí này là bắt buộc, không phải
thẩm mỹ: nó là cột duy nhất khiến cả 5 edge mới đều đi xuôi trái→phải. Đặt chỗ khác thì
`spawn`/`advance`/`prune` (cột `cycle`/`drift`, bên trái) phải vẽ ngược về trái và cắt qua node
khác.

```python
{
    "id": "store",
    "title": "Kho cụm",
    "color": "#7a6a9b",
    "soft": "#f0edf6",
    "note": "Global vector: dict[(scene_token, object_id)] -> [SprayCluster]. Reset khi sang cảnh mới; chỉ sống trong RAM của PlumeTransform._state.",
},
```

### Bước 2 — thêm 1 node vào `NODE_SPECS`

Chèn cuối danh sách (sau node `merge`). Node này là **đoạn khai báo**, không phải một hàm, nên
dùng dạng `qualname: None` + `start_line`/`end_line` giống node `merge` đang làm:

```python
{
    "id": "PlumeState._clusters",
    "group": "store",
    "file": "spray/plume_state.py",
    "qualname": None,
    "start_line": 291,
    "end_line": 300,
    "label": "_clusters",
    "owner": "PlumeState",
    "description": "Global vector giữ cụm sống qua frame: dict[(scene_token, object_id)] -> [SprayCluster]. ghi ở spawn, cập nhật ở advance, xoá ở prune, đọc ở select_alive. Không ghi ra đĩa.",
    "patterns": [],
    "highlight_all": True,
},
```

**Không** đặt `"id"` trùng với `PlumeState.spawn` / `.advance` / `.prune` / `.select_alive`
đã có. `build_edges()` tách `short_index` theo `node_id.split(".")[-1]`, nên `_clusters` là
duy nhất — không sinh edge giả.

### Bước 3 — thêm 5 edge

`build_edges()` (dòng 605-664) tự dò call-site bằng `ast`, nhưng node `_clusters` là **dữ liệu**
chứ không phải hàm được gọi, nên phải khai tay. Đặt cạnh hai edge `flow` hiện có ở dòng 652-653.

Dùng đúng 3 `kind` để phân biệt loại thao tác trên kho — CSS đã có sẵn luật cho `flow`
(`stroke-dasharray`), cần thêm 2 luật mới ở bước 4:

```python
edges.add(("PlumeState.spawn", "PlumeState._clusters", "call"))
edges.add(("PlumeState.advance", "PlumeState._clusters", "call"))
edges.add(("PlumeState.prune", "PlumeState._clusters", "call"))
edges.add(("PlumeState._clusters", "PlumeState.select_alive", "call"))
edges.add(("PlumeTransform.__call__", "PlumeState._clusters", "retain"))
```

`retain` = state được giữ qua frame (khác `call` = gọi hàm, khác `flow` = chảy dữ liệu).

Năm edge này **không** được phát sinh trùng với edge `ast` nào. Sau khi thêm, chạy bước 6 để đếm.

### Bước 4 — CSS cho `kind` mới

Trong `PAGE` (template HTML nhúng), tìm dòng 880:

```
.edge[data-kind="flow"] .line{stroke-dasharray:5 4}
```

Thêm ngay dưới nó:

```
.edge[data-kind="retain"] .line{stroke-dasharray:2 3;stroke-width:1.2;opacity:.75}
```

Chỉ thêm dòng này. **Không** đổi màu, không đổi `stroke` của các edge khác.

### Bước 5 — không sửa gì khác

`FORMULA_TARGETS` (dòng 284-298) có **13** phần tử, khớp đúng **13** khối `\[...\]` trong
`docs/pipeline-map.md` (PM vừa đếm: `grep -c '^\\\[' docs/pipeline-map.md` → `13`). Mục §3d mới
**không** chứa khối công thức nào. Nếu `read_formulas()` raise `formula count changed` thì bạn
đã vô tình thêm/bớt công thức trong MD — **DỪNG, báo PM**, đừng sửa `FORMULA_TARGETS` cho khớp.

Không sửa `spray/*.py`, không sửa `docs/pipeline-map.md`, không sửa test, không thêm dependency.

### Bước 6 — build + verify

```bash
cd /Users/huynguyen/projects/bevfusion-spray-pilot
/opt/anaconda3/bin/python scripts/build_pipeline_graph.py
```

Phải thấy:

```
EXTRACT_OK 3/3 random samples verbatim
nodes=28 edges=29
groups: data=7, entry=1, cycle=7, drift=3, store=1, raycast=7, output=2
```

Nếu số khác: **DỪNG, báo PM kèm output nguyên văn.** Đừng chỉnh số trong brief.

Rồi kiểm JSON thật, dán output vào báo cáo:

```bash
/opt/anaconda3/bin/python - <<'EOF'
import json
d = json.load(open('docs/pipeline-graph.json'))
n = {x['id']: x for x in d['nodes']}
c = n['PlumeState._clusters']
print('node:', c['label'], c['owner'], c['group'], c['file'], c['start_line'], c['end_line'])
print('code starts:', c and d['sources']['PlumeState._clusters']['code'].splitlines()[0].strip())
print('code ends  :', d['sources']['PlumeState._clusters']['code'].splitlines()[-1].strip())
print('x,y:', c['x'], c['y'], '| width', d['width'], 'height', d['height'])
for e in d['edges']:
    if 'PlumeState._clusters' in (e['source'], e['target']):
        print('edge:', e['source'], '->', e['target'], e['kind'], '| path ok:', 'path' in e and len(e['path']) > 10)
EOF
```

Kỳ vọng:
- `code starts:` là `def __init__(self, config: PlumeStateConfig | None = None) -> None:`
- `code ends  :` là dòng `self._rng = np.random.default_rng(0)`
- đúng **5** dòng `edge:`
- `path ok: True` cả 5

Rồi chạy lại toàn bộ test (phải y nguyên 207, ticket này không đụng code Python nào được test):

```bash
/opt/anaconda3/bin/python -m pytest -q
```

Rồi render bản HTML bài viết (theo `AGENTS.md`, phải chạy cùng lượt):

```bash
/opt/anaconda3/bin/python scripts/render_pipeline_map.py
```

### Bước 7 — báo cáo

Ghi vào câu trả lời cuối:
1. Output nguyên văn của `build_pipeline_graph.py` (3 dòng marker).
2. Output nguyên văn khối Python kiểm JSON ở trên.
3. Output `pytest -q` (dòng cuối).
4. `git status --short` — kỳ vọng chỉ có: `M docs/pipeline-graph.html`,
   `M docs/pipeline-graph.json`, `M docs/pipeline-map.html` (do renderer sinh), và
   `docs/pipeline-map.md` nếu PM chưa commit (PM đã sửa file này; **không** revert nó).
5. Nếu bước nào lệch kỳ vọng: nói rõ bước nào, output nguyên văn, và **dừng**.

---

## 3. Ràng buộc

- **Không commit, không `git add`.**
- Không sửa `spray/**`, `tests/**`, `docs/pipeline-map.md`.
- Không "tiện tay" sửa style, không đổi palette các nhóm cũ, không đổi layout logic
  (`layout()`, `route_edges()` giữ nguyên — code đã tự xử lý cột mới và tự xếp lane cho edge
  nhảy ≥3 cột).
- Không thêm node/edge nào khác ngoài 1 node + 5 edge ở trên.
- Nếu `route_edges()` vẽ edge đè lên node (`store` là cột 4, `PlumeTransform.__call__` là cột 1
  ⇒ khoảng cách 3 cột, rơi vào nhánh `target_column - source_column >= 3` dùng `lane_y`), cứ để
  nguyên và **báo PM** kèm mô tả — đừng tự viết lại router.

## 4. Xong khi

- `build_pipeline_graph.py` exit 0, in `EXTRACT_OK`, `nodes=28 edges=29`, `store=1`.
- 5 edge của `_clusters` có trong JSON, có `path`.
- `pytest -q` → 207 passed.
- `docs/pipeline-graph.html` và `docs/pipeline-map.html` đã regenerate.
- Báo cáo đủ 5 mục ở Bước 7. Không commit.
