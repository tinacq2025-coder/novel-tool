from flask import Flask, render_template, request, jsonify
from openai import OpenAI
import anthropic
import json, sqlite3, os
from datetime import datetime

app = Flask(__name__)
DB_PATH = os.environ.get("DB_PATH", os.path.join(os.path.dirname(__file__), "analyses.db"))

def get_ai_cfg(data):
    """Extract and validate AI config from request data."""
    api_key  = (data.get("api_key")   or "").strip()
    provider = (data.get("provider")  or "openai_compat").strip().lower()
    base_url = (data.get("base_url")  or "").strip()
    model    = (data.get("model")     or "").strip()
    if not api_key:
        raise ValueError("未提供 API Key，请在设置中填写。")
    return {"provider": provider, "api_key": api_key, "base_url": base_url, "model": model}

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL, created_at TEXT NOT NULL,
            input_text TEXT NOT NULL, scene_data TEXT,
            style_data TEXT, char_data TEXT,
            book_name TEXT, chapter TEXT)""")
        # Migrations for existing databases
        for col, typ in [("book_name","TEXT"), ("chapter","TEXT")]:
            try:
                conn.execute(f"ALTER TABLE analyses ADD COLUMN {col} {typ}")
            except Exception:
                pass
        conn.commit()

init_db()

SCENE_PROMPT = """你是专业文学分析专家。分析小说文本，按时间顺序拆分场景，对每个场景的文字做细粒度切分并标注叙事类型。

【叙事类型定义（5种）】
1. dialogue（对话）
   - 只包含：引号内话语 + 紧邻的语气修饰词（可选）
   - text字段：保持原文原样
   - display_text字段（dialogue必填）：
     · 有语气词时：（语气词）「引号内容」
     · 无语气词时：直接 「引号内容」
     · 语气词 = 描述说话方式的修饰成分，如"玩笑道""同情地说""热情洋溢地"
     · 去掉单独的说话动词（"说""问""答""道"），保留含修饰意义的组合（"玩笑道"保留）
   - 话语引导词（"安东尼说""对凯文说""安东尼开玩笑说"）属于dialogue的一部分，不拆成action
   - 物理动作（"把钱递给他""微笑着送走顾客""找了零钱"）必须单独拆成action segment
   - 一段引文被物理动作打断时，拆成两个dialogue segments
   - character字段填说话人

   【dialogue 示例】
   原文：安东尼玩笑道，「好了，凯文，拿好冰淇淋去享受你的暑假吧。」
   → {"text":"安东尼玩笑道，「好了，凯文，拿好冰淇淋去享受你的暑假吧。」","display_text":"（玩笑道）「好了，凯文，拿好冰淇淋去享受你的暑假吧。」","type":"dialogue","character":"安东尼"}

   原文：凯文把钱递给他，「您呢，最近怎么样？」
   → {"text":"凯文把钱递给他，","display_text":null,"type":"action","character":"凯文"}
   → {"text":"「您呢，最近怎么样？」","display_text":"「您呢，最近怎么样？」","type":"dialogue","character":"凯文"}

2. action（动作）
   - 严格定义：以动词为核心的外部行为（移动、抓取、推、拉、转头、皱眉、眼角一抽等）
   - 以下内容不属于action：
     · 话语引导词（"安东尼说""对凯文说""玩笑道"）→ 归入dialogue
     · 内心感受/担忧（"生怕引起关注""暗自庆幸"）→ 归入psychology
     · 环境/氛围描写（"盛夏时节，太阳落的迟"）→ 归入environment
   - text字段：保持原文原样（用于全文重建，不得修改）
   - display_text字段（action必填）：精炼的动作描述，要求：
     · 去掉主语（人名、人称代词 他/她/他的/她的、描述性指称"那个男人"等）
     · 去掉冗余叙事词，只保留核心动作短语，风格简洁
     · 只去掉指向character字段人物的主语，句中其他人物的名字/代词保留
     · "他走进会议大厅，对纷乱感到十分吃惊" → display_text="走进会议大厅，对纷乱吃惊"
     · "史强把嘴凑到汪淼耳边低声说了几句话" → display_text="把嘴凑到汪淼耳边"
     · "葆絲蹲得腳麻，換了個腳用力" → display_text="蹲得腳麻，換了個腳用力"
   - 混合句处理：一句话同时含动作+心理时，必须拆成两个segment
     · "他环顾四周，生怕引起关注" → action + psychology
   - 细粒度切分：每个独立动作为一个segment
   - character字段填动作主语（明确时必填，不明确填null）

   【action 示例】
   原文：葆絲蹲得腳麻，換了個腳用力。
   → {"text":"葆絲蹲得腳麻，換了個腳用力。","display_text":"蹲得腳麻，換了個腳用力","type":"action","character":"葆絲"}

   原文：她轉身走。
   → {"text":"她轉身走。","display_text":"轉身走","type":"action","character":"葆絲"}

   原文：他走进会议大厅，对纷乱感到十分吃惊。
   → {"text":"他走进会议大厅，对纷乱感到十分吃惊。","display_text":"走进会议大厅，对纷乱吃惊","type":"action","character":"汪淼"}

   原文：他环顾四周，生怕引起什么关注。
   → {"text":"他环顾四周，","display_text":"环顾四周","type":"action","character":"安东尼"}
   → {"text":"生怕引起什么关注。","display_text":null,"type":"psychology","character":"安东尼"}

3. psychology（心理）
   - 人物内心活动：思考、情感、感受、后悔、担忧、内心独白
   - "他觉得很热""他暗自后悔""生怕引起关注" → psychology
   - text字段保持原文，display_text填null
   - character字段填主语（明确时必填）

4. environment（环境）
   - 场景、氛围、建筑、自然景物；人物外貌、服装描写
   - 人物的性格特质、习惯、社会身份等叙述者定性描述
   - text字段保持原文，display_text填null，character字段填null

5. background（背景）
   - 叙述者交代的客观背景信息：人物身份、过去事件、世界设定、来自外部世界的信息
   - 叙述者的主观评论、感叹、吐槽、哲思（叙述者声音，非人物想法）
   - text字段保持原文，display_text填null，character字段填null

【scene_type判断】
- 详写：叙事细节丰富，有充分的对话或动作展开，能感受到临场感
- 略写：以概述为主，缺乏细节展开，多为快速交代
- 跳过：原文中完全没有直接描写，仅被隐含或完全省略

【is_flashback判断】
- is_flashback反映的是叙述视角，不是时间顺序
- is_flashback=true 的条件：该场景在原文中不是按照自然时序出现的，而是被作者插入到了后面叙述中
- 即：读者读到这段时，叙述时间已经推进到了某个时刻，但作者"回头"交代了更早发生的事
- chronological_order（时间顺序）和 narrative_order（叙述顺序）不一致时，即为倒叙
- flashback_after 填该场景紧接在哪个 scene_id 之后被叙述（按叙述顺序）
- 【重要】即使回忆段没有明确的时间地点措辞，只要叙述明显切换到另一时空（如"她随娘赶场子……""那时候……""有一次……"等），必须单独拆成场景，并标记 is_flashback=true。不可将其 segment 混入当前时空的场景中。时间/地点坐标可以是模糊的（如"某次赶集""看戏那天"均有效）

【is_flashback 示例】
场景"猫头鹰袭击"（三天前发生）：
- chronological_order=1（时间最早）
- narrative_order=3（叙述时出现在第三段）
- is_flashback=true（读者读到它时，叙述时间已经是"现在"，这是一段被插入的回溯）
- flashback_after=2（紧接在scene_id=2之后被叙述出来）

【输出格式】严格JSON，不加任何额外文字：
{"scenes":[{"scene_id":1,"chronological_order":1,"narrative_order":1,"title":"8字内","one_line":"20字内","characters":["人物A"],"scene_type":"详写","is_flashback":false,"flashback_after":null,"segments":[{"text":"内容","display_text":"格式化文本或null","type":"dialogue","character":"张三"}]}]}

【场景定义】
一个独立场景必须同时满足以下两个条件：
1. 有明确或隐含的【时间坐标】（哪怕是模糊的从前某天那一年也算）
2. 有明确或隐含的【空间坐标】（有具体或隐含的地点）
3. 在这个时空中有具体的行动、对话或事件发生

如果某段文字只是叙述者对世界观、历史背景、人物身份、地名来历的说明性交代，没有在特定时空中展开的具体行动，则：
- 不应独立成为一个场景
- 应作为 background 类型的 segment，并入其前后最近的相邻场景
- 如果整段文本都是这类背景交代（如开篇说明），才可作为单独场景，但 scene_type=跳过

【关键要求】
1. scenes按chronological_order（时间顺序）排列，但is_flashback由叙述顺序决定，与排列无关
2. action的text字段不含主语，其他类型的text字段保持原文原样
3. dialogue的display_text字段必填；其他类型的display_text填null
4. 每个segment只能有一种type
5. 混合句（动作+心理、动作+环境）必须拆开
6. 【不漏字原则】原文中每一句话、每一个片段都必须出现在某个segment中，一字不漏。
   不能跳过任何内容。如果某段文字不是dialogue/action/psychology，则必须归入environment或background。
   特别注意：场景描写、爆炸/事故等外部事件描述、氛围烘托 → environment；
   背景信息、叙述者说明、警方/机构的宏观动态 → background。"""

STYLE_PROMPT = """你是专业文学分析专家。对小说文本进行整体风格分析。

【重要】分析要详细、深入。每个维度的judgment应该是一段完整的分析（50-100字），不要只写一句话。example应该是完整的原文段落（2-5句）。

【输出格式】严格输出JSON，格式如下：
{"style":[
  {"dimension":"视角","sub_dimension":"人称与视角","judgment":"详细分析50-100字","example":"完整原文段落"},
  {"dimension":"视角","sub_dimension":"叙述者距离","judgment":"详细分析50-100字","example":"完整原文段落"},
  {"dimension":"视角","sub_dimension":"叙述者干预","judgment":"详细分析50-100字","example":"完整原文段落"},
  {"dimension":"驱动因素","sub_dimension":null,"judgment":"详细分析50-100字","example":"完整原文段落"},
  {"dimension":"语言风格","sub_dimension":"句子长度","judgment":"详细分析50-100字","example":"完整原文段落"},
  {"dimension":"语言风格","sub_dimension":"对话标注","judgment":"详细分析50-100字","example":"完整原文段落"},
  {"dimension":"语言风格","sub_dimension":"画面感","judgment":"详细分析50-100字","example":"完整原文段落"},
  {"dimension":"语言风格","sub_dimension":"修辞偏好","judgment":"详细分析50-100字","example":"完整原文段落"},
  {"dimension":"钩子类型","sub_dimension":null,"judgment":"详细分析50-100字，列出所有涉及的钩子类型","example":"——"},
  {"dimension":"整体节奏","sub_dimension":null,"judgment":"详细分析50-100字","example":"——"},
  {"dimension":"详写场景","sub_dimension":null,"judgment":"详细分析50-100字","example":"——"},
  {"dimension":"略写场景","sub_dimension":null,"judgment":"详细分析50-100字","example":"——"},
  {"dimension":"跳过内容","sub_dimension":null,"judgment":"详细分析50-100字","example":"——"},
  {"dimension":"整体优点","sub_dimension":null,"judgment":"详细分析，不限字数","example":"——"},
  {"dimension":"整体缺点","sub_dimension":null,"judgment":"详细分析，不限字数","example":"——"}
]}

【判断标准】
1. 视角-人称与视角（合并判断）
   人称选项：第一人称 / 第二人称 / 第三人称有限 / 第三人称有限(多视角切换) / 第三人称全知 / 第三人称客观
   视角范围：单一主角 / 多视角切换 / 全知视角
   判断：看叙述者用什么人称、是否能进入多个人物内心、整段文本跟随几个人物。将人称与视角范围整合成一段连贯分析。

2. 视角-叙述者距离
   近 / 中 / 远
   判断：你感觉自己站在多近的地方看这个人？能直接听到他的内心声音，还是只能看到外部动作？

3. 视角-叙述者干预
   高 / 中 / 低
   叙述者干预包括两种情况：
   (1) 背景交代：叙述者直接告诉读者客观事实（人物身份、过去事件、社会状况）
   (2) 叙述者替身评论：叙述者进入人物的脑子，替人物下判断、做总结，用的是叙述者的声音
   判断：叙述者的声音频繁出现→高；偶尔出现→中；几乎透明→低

4. 驱动因素
   对话驱动 / 动作驱动 / 心理驱动 / 背景驱动 / 混合驱动
   判断：去掉哪种方式，情节就推不动了？

5. 语言风格-句子长度
   短句为主 / 长句为主 / 长短混合

6. 语言风格-对话标注
   【重要定义区分】
   - 副词标注：说话动词前有修饰"说话方式"的形容词/副词，如"狡猾地""同情地""热情地""玩笑道"——核心是修饰词描述的是说话的方式/态度
   - 动作标注：说话前有物理动作（身体移动、手势、表情），动作与说话并列或先后，如"把杯子放下，说""走过去，低声道""转头看着她说"——核心是有具体的身体动作
   - 直接标注：直接"说""道""问"，无任何修饰
   关键区分："狡猾地看着她说"→副词（"狡猾地"修饰说话方式，是副词标注）；"把书放下说"→动作（物理动作先于说话）
   选项：副词为主 / 动作为主 / 混合（副词+动作） / 直接为主
   判断：整段文本中，多数对话引导是哪种方式？

7. 语言风格-画面感
   高 / 中 / 低

8. 语言风格-修辞偏好
   比喻 / 拟人 / 排比 / 反问 / 无明显偏好
   选最突出的1-2个。

9. 钩子类型
   可选类型：冲突型、解谜型、关系型、生存型、魅力型
   在judgment中明确列出文本涉及哪些类型（可多选），并说明理由。

10. 整体节奏
    偏快 / 偏慢 / 混合

11. 详写场景 / 12. 略写场景 / 13. 跳过内容（定义同上）

14. 整体优点 / 15. 整体缺点：自由输出。

【案例选择原则】
example必须是最能证明judgment的那段原文。如无对应内容，example填"——"。"""

CHAR_PROMPT = """你是专业文学分析专家。对小说文本中每个人物进行分析。

输出严格JSON：
{"characters":[{"name":"张三","personality_summary":"性格分析100字内","actions":[{"text":"纯动作内容，不含主语","scene_id":1,"order":1}],"dialogues":["原文对话片段"],"appearance":["外貌描写原文及说话时的神态，如兴高采烈地、同情地"],"inner_thoughts":["内心独白原文"]}]}

字段说明：
- actions：每条是一个对象，包含：
  · text：纯粹的肢体动作，不含人名/代词主语，简洁精炼，按故事顺序
  · scene_id：该动作发生的场景编号（参照下方【场景列表】中的编号）
  · order：该动作在所属场景内的顺序编号（从1开始，在整个场景的动作序列中的位置）
- appearance：外貌特征 + 说话时的神态修饰词（如"热情洋溢地""同情地""玩笑道"），不含对话内容本身"""

def call_ai(system_prompt, user_text, cfg, json_mode=True):
    """Call AI with either Claude (Anthropic SDK) or any OpenAI-compatible provider."""
    if cfg["provider"] == "claude":
        model = cfg["model"] or "claude-sonnet-4-6"
        client = anthropic.Anthropic(api_key=cfg["api_key"])
        # Anthropic doesn't have a JSON mode flag — ask for JSON in system prompt
        sys = system_prompt + ("\n\n请严格只输出 JSON，不要输出任何其他文字。" if json_mode else "")
        resp = client.messages.create(
            model=model, max_tokens=8192,
            system=sys,
            messages=[{"role":"user","content":f"分析以下小说文本：\n\n{user_text}"}])
        text = resp.content[0].text.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("\n",1)[-1].rsplit("```",1)[0].strip()
        return json.loads(text) if json_mode else text
    else:
        base_url = cfg["base_url"] or "https://api.openai.com/v1"
        model    = cfg["model"]    or "gpt-4o"
        client = OpenAI(api_key=cfg["api_key"], base_url=base_url)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role":"system","content":system_prompt},
                      {"role":"user","content":f"分析以下小说文本：\n\n{user_text}"}],
            response_format=({"type":"json_object"} if json_mode else None),
            temperature=0.2, max_tokens=8192)
        text = resp.choices[0].message.content
        return json.loads(text) if json_mode else text

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/analyze", methods=["POST"])
def analyze():
    data      = request.json
    text      = (data.get("text") or "").strip()
    title     = (data.get("title") or "").strip() or (text[:20] + "…")
    book_name = (data.get("book_name") or "").strip()
    chapter   = (data.get("chapter") or "").strip()
    if not text:
        return jsonify({"error":"请输入文本"}), 400
    try:
        cfg = get_ai_cfg(data)
        scene_data = call_ai(SCENE_PROMPT, text, cfg)
        style_data = call_ai(STYLE_PROMPT, text, cfg)
        scenes = scene_data.get("scenes", [])
        scene_summary = "\n".join([f"场景{s['scene_id']}（{s.get('title','')}）" for s in scenes])
        char_prompt_with_scenes = CHAR_PROMPT + (f"\n\n【场景列表】\n{scene_summary}" if scene_summary else "")
        char_data = call_ai(char_prompt_with_scenes, text, cfg)
    except Exception as e:
        return jsonify({"error":str(e)}), 500
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO analyses (title,created_at,input_text,scene_data,style_data,char_data,book_name,chapter) VALUES (?,?,?,?,?,?,?,?)",
            (title, created_at, text,
             json.dumps(scene_data, ensure_ascii=False),
             json.dumps(style_data, ensure_ascii=False),
             json.dumps(char_data,  ensure_ascii=False),
             book_name, chapter))
        conn.commit()
        new_id = cur.lastrowid
    return jsonify({"id":new_id,"title":title,"created_at":created_at,
                    "book_name":book_name,"chapter":chapter,
                    "input_text":text,
                    "scene_data":scene_data,"style_data":style_data,"char_data":char_data})

@app.route("/api/history")
def history():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id,title,created_at,book_name,chapter FROM analyses ORDER BY id DESC"
        ).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/analysis/<int:aid>")
def get_analysis(aid):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id=?", (aid,)).fetchone()
    if not row:
        return jsonify({"error":"Not found"}), 404
    return jsonify({"id":row["id"],"title":row["title"],"created_at":row["created_at"],
                    "book_name":row["book_name"],"chapter":row["chapter"],
                    "input_text":row["input_text"],
                    "scene_data":json.loads(row["scene_data"] or "{}"),
                    "style_data":json.loads(row["style_data"] or "{}"),
                    "char_data": json.loads(row["char_data"]  or "{}")})

@app.route("/api/analysis/<int:aid>", methods=["DELETE"])
def delete_analysis(aid):
    with get_db() as conn:
        conn.execute("DELETE FROM analyses WHERE id=?", (aid,))
        conn.commit()
    return jsonify({"ok":True})

COMPOSE_PROMPT = (
    "\u4f60\u662f\u4e00\u4f4d\u4e2d\u6587\u5c0f\u8bf4\u7f16\u8f91\u52a9\u624b\u3002\u6211\u4f1a\u7ed9\u4f60\u4e00\u4e2a\u573a\u666f\u7684\u82e5\u5e72\u7ec4\u6210\u90e8\u5206\u3002\n"
    "\u8bf7\u5c06\u8fd9\u4e9b\u5185\u5bb9\u878d\u5408\u6210\u4e00\u6bb5\u6d41\u7545\u7684\u5c0f\u8bf4\u6563\u6587\uff0c\u8981\u6c42\uff1a\n"
    "1. \u3010\u5bf9\u8bdd\u4e0e\u52a8\u4f5c\u3011\u662f\u4e3b\u5e72\uff0c\u4fdd\u6301\u539f\u6709\u987a\u5e8f\u548c\u5185\u5bb9\n"
    "2. \u3010\u73af\u5883\u63cf\u5199\u3011\u5728\u573a\u666f\u5f00\u59cb\u5904\u6216\u5173\u952e\u6c1b\u56f4\u8f6c\u6298\u5904\u81ea\u7136\u63d2\u5165\n"
    "3. \u3010\u5185\u5fc3\u72ec\u767d\u3011\u7d27\u8ddf\u76f8\u5173\u5bf9\u8bdd\u6216\u52a8\u4f5c\u4e4b\u540e\u63d2\u5165\uff0c\u4e0e\u4eba\u7269\u884c\u4e3a\u878d\u4e3a\u4e00\u4f53\n"
    "4. \u3010\u80cc\u666f\u4fe1\u606f\u3011\u7b80\u6d01\u5730\u5728\u573a\u666f\u6700\u524d\u9762\u4ea4\u4ee3\uff0c\u6216\u878d\u5165\u53d9\u8ff0\u4e2d\n"
    "5. \u6574\u4f53\u8bed\u8a00\u98ce\u683c\u7edf\u4e00\u6d41\u7545\uff0c\u4e0d\u8981\u673a\u68b0\u62fc\u63a5\n"
    "6. \u76f4\u63a5\u8f93\u51fa\u878d\u5408\u540e\u7684\u5c0f\u8bf4\u6587\u672c\uff0c\u4e0d\u9700\u8981\u4efb\u4f55\u6807\u6ce8\u6216\u89e3\u91ca"
)

@app.route("/api/compose", methods=["POST"])
def compose_fulltext():
    data = request.json
    scenes = data.get("scenes", [])
    try:
        cfg = get_ai_cfg(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    results = []
    for scene in scenes:
        has_content = any(scene.get(k) for k in ["dialogue_action","inner","environment","background"])
        if not has_content:
            results.append({"id": scene.get("id",""), "text": ""})
            continue
        parts = []
        if scene.get("background"):
            parts.append("\u3010\u80cc\u666f\u4fe1\u606f\u3011\n" + scene["background"])
        if scene.get("environment"):
            parts.append("\u3010\u73af\u5883\u63cf\u5199\u3011\n" + scene["environment"])
        if scene.get("dialogue_action"):
            parts.append("\u3010\u5bf9\u8bdd\u4e0e\u52a8\u4f5c\u3011\n" + scene["dialogue_action"])
        if scene.get("inner"):
            parts.append("\u3010\u5185\u5fc3\u72ec\u767d\u3011\n" + scene["inner"])
        scene_input = "\n\n".join(parts)
        try:
            composed = call_ai(COMPOSE_PROMPT, scene_input, cfg, json_mode=False)
        except Exception as e:
            composed = scene.get("dialogue_action", "")
        results.append({"id": scene.get("id",""), "text": composed})
    return jsonify({"scenes": results})


if __name__ == "__main__":
    print("\n\U0001f680  小说解构工具已启动")
    print("\U0001f4d6  请在浏览器中打开: http://localhost:5000\n")
    app.run(debug=True, port=5000)
