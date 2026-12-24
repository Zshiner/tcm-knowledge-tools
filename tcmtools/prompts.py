"""Prompts, tool definitions and tool replies, exactly as sent to the models (in Chinese)."""

# System prompt of the first stage of the no-lookup controls.
ROLE = '你是一位中医辨证助手，按辨证论治的步骤工作：先辨病，再辨证（定病位、定病性），最后综合作出结论。\n'

# System prompt of the information-gathering stage (tools and placebo).
SYSTEM_TOOLS = ('你是一位中医辨证助手，按辨证论治的步骤工作：先辨病，再辨证（定病位、定病性），最后综合作出结论。\n'
 '你有下面几个工具。用哪些、用几次，由你根据本题的需要自己决定；可以在一次回复里同时调用多个工具。\n'
 '1. 题型判断（tixing_panduan）：查资料前先用它。你自己判断本题是定证型的题（题目要你从给出的一批证型（证候名，如 肝郁脾虚证、湿热蕴结证）里选），还是定证素的题（题目要你从给出的一批证素（病位、病性，如 '
 '脾、肾、痰、湿、气虚）里选），把判断交给它；它按对照表告诉你这类题该用哪个工具。先判断题型，再用别的工具。\n'
 '2. 病证分型查询（bingzheng_fenxing）：先辨出本例的病名，再用它查教材和诊疗方案里这个病有哪些证候分型、各证是什么表现。题目要你定证型、证候时，先用它，把结论放在这个病的分型范围里考虑。适用范围：定证型的题。\n'
 '3. '
 '证素核对（zhengsu_hedui）：把你初步答案里的证素交给它；它对照本例病历，按《证素辨证学》各证素的判据（特征症、主要表现、相关症、否定症）和国标、三基标准库，逐个核对有没有依据。题目要你判断证素时用，下结论前把初步答案核对一遍。它只核对你初步答案里的证素，不替你下结论。适用范围：定证素的题。\n'
 '工具只提供知识和证据，不替你下结论。需要的工具都调用完之后，严格按题目要求的格式给出最终答案，不要输出别的内容。')

# The same prompt without the routing step (control "fixed_type").
SYSTEM_FIXED_TYPE = ('你是一位中医辨证助手，按辨证论治的步骤工作：先辨病，再辨证（定病位、定病性），最后综合作出结论。\n'
 '你有下面几个工具。用哪些、用几次，由你根据本题的需要自己决定；可以在一次回复里同时调用多个工具。\n'
 '1. 病证分型查询（bingzheng_fenxing）：先辨出本例的病名，再用它查教材和诊疗方案里这个病有哪些证候分型、各证是什么表现。题目要你定证型、证候时，先用它，把结论放在这个病的分型范围里考虑。\n'
 '2. 证素核对（zhengsu_hedui）：把你初步答案里的证素交给它；它对照本例病历，按《证素辨证学》各证素的判据（特征症、主要表现、相关症、否定症）和国标、三基标准库，逐个核对有没有依据。题目要你判断证素时用，下结论前把初步答案核对一遍。它只核对你初步答案里的证素，不替你下结论。\n'
 '工具只提供知识和证据，不替你下结论。需要的工具都调用完之后，严格按题目要求的格式给出最终答案，不要输出别的内容。')

# Appended to the question while gathering information.
GATHER = '这一步先不要作答。请按上面的说明调用你需要的工具查资料（可以一次调用多个，也可以分几次）；查够了，或者你认为本题不需要工具，就只回复“查完了”三个字。'

# States the preliminary (zero-shot) answer while gathering information.
INITIAL_NOTE = '你此前对本题的初步答案是：{init}。'

# Presents the tool outputs in the answering stage.
REFER = '\n\n【参考资料】下面是你刚才自己调用工具查到的内容。工具只提供知识和证据，可能不全，也可能与本例不完全对应；结论由你综合病历后自己作出。\n{materials}\n\n请综合病历和以上资料，严格按题目要求的格式给出最终答案，不要输出别的内容。'

# Control "self_review".
SELF_REVIEW = '\n\n你此前对本题的初步答案是：{init}。\n请对照病历把初步答案逐项再核对一遍（没有别的资料可查），然后严格按题目要求的格式给出最终答案，不要输出别的内容。'

# Control "one_sentence".
ONE_SENTENCE = '\n注意：证素随证名而定。请先在心里归纳出本例的主证（病历里另有主证解释不了的主症时，再加一个兼证），只选这一两个证名所包含的证素，不要把凡是沾边的都选上。'

# Control "self_listed", first stage.
SELF_LISTED_ASK = '这一步先不要作答。请先辨出本例的中医病名，再从题目的候选里列出这个病常见的证型（照抄候选里的原词，不超过 8 个）。只写“病名：…”和“这个病常见的证型：…”两行，不要写别的。'

# Control "self_listed", second stage.
SELF_LISTED_REFER = '\n\n【参考资料】下面是你刚才自己辨的病名和列出的这个病常见的证型：\n{names}\n\n请综合病历和以上资料，严格按题目要求的格式给出最终答案，不要输出别的内容。'

# Question of the obesity task.
OBESITY_QUESTION = ('你是一位经验丰富的中医专家。\n'
 '患者病案记载的表现如下（未列出的表现病案中未记载）：\n'
 '{case}\n'
 '请从以下候选证素中选出所有适用的（可多选）：{labels}\n'
 'out 中只能使用候选列表里的原词，不要改写、合并或增减字词。\n'
 '请以 JSON 格式回答，格式为：\n'
 '{{"out": ["证素1", "证素2"], "prob": [置信度1(0~1之间的小数), 置信度2(0~1之间的小数)]}}\n'
 '注意：prob 必须是 0~1 之间的小数（fraction），例如 0.85；不要使用百分制（如 85）。\n'
 '只输出这一个 JSON 对象，不要输出分析过程或其他文字。')

# Question type that each knowledge tool applies to.
SCOPE = {'bingzheng_fenxing': '定证型', 'zhengsu_hedui': '定证素'}

TYPES = {'定证型': '题目要你从给出的一批证型（证候名，如 肝郁脾虚证、湿热蕴结证）里选', '定证素': '题目要你从给出的一批证素（病位、病性，如 脾、肾、痰、湿、气虚）里选'}

TOOL_CN = {'bingzheng_fenxing': '病证分型查询', 'zhengsu_hedui': '证素核对'}

TOOL_USE = {'bingzheng_fenxing': '先辨出本例的病，查这个病的证候分型，把结论放在分型范围里考虑', 'zhengsu_hedui': '把你初步答案里的证素交给它，逐个核对在本例有没有依据'}

# Tool definitions sent to the model.
ROUTING_SCHEMA = {'type': 'function',
 'function': {'name': 'tixing_panduan',
              'description': '题型判断：查资料前先用它。你自己判断本题属于哪一类题，把判断交给它；它按固定的对照表告诉你这类题该用哪个工具。它不看病历，不替你辨证。',
              'parameters': {'type': 'object',
                             'required': ['question_type'],
                             'properties': {'question_type': {'type': 'string',
                                                              'enum': ['定证型', '定证素'],
                                                              'description': '你对本题题型的判断。定证型：题目要你从给出的一批证型（证候名，如 '
                                                                             '肝郁脾虚证、湿热蕴结证）里选；定证素：题目要你从给出的一批证素（病位、病性，如 脾、肾、痰、湿、气虚）里选。'}}}}}

LOOKUP_SCHEMA = {'type': 'function',
 'function': {'name': 'bingzheng_fenxing',
              'description': '病证分型查询：给出你辨出的病名，返回教材和国家中医药管理局中医诊疗方案里这个病的证候分型和各证的表现。只提供该病的分型知识，不替你辨证。',
              'parameters': {'type': 'object',
                             'required': ['disease'],
                             'properties': {'disease': {'type': 'string', 'description': '你辨出的中医病名，如 中风病、胸痹心痛病、眩晕病、消渴病、混合痔'},
                                            'western_name': {'type': 'string', 'description': '对应的西医病名（知道就填），如 脑梗死、冠心病心绞痛、2型糖尿病'}}}}}

VERIFY_SCHEMA = {'type': 'function',
 'function': {'name': 'zhengsu_hedui',
              'description': '证素核对：把你准备选的证素交给它，它对照本例病历，按《证素辨证学》的证素判据和国标、三基标准库逐个核对有没有依据。只核对你交来的证素，不替你下结论。',
              'parameters': {'type': 'object',
                             'required': ['elements'],
                             'properties': {'elements': {'type': 'array',
                                                         'items': {'type': 'string'},
                                                         'description': '你准备选的证素，照抄题目候选里的原词，如 ["脾", "湿", "气虚"]'}}}}}

# Appended to the descriptions of the two knowledge tools.
SCOPE_NOTE = {'bingzheng_fenxing': '适用范围：定证型的题。', 'zhengsu_hedui': '适用范围：定证素的题。'}

# Replies of the tools when a call does not apply.
TYPE_FIRST = '还没有判断题型：请先用题型判断（tixing_panduan）报出你对本题题型的判断，再用这个工具。'

TYPE_BAD = '参数不对：question_type 只能填“定证型”或“定证素”。'

NO_ITEMS = '证素核对：本例的病历是整段文字，没有逐项记录的表现，无法逐个证素核对。若本题是定证型的题，请重新做题型判断，再用病证分型查询。'

# Replies used by the control "fixed_type".
LOOKUP_NA_FIXED = '病证分型查询：本题要定的是证素，不按病的分型来选。请用证素核对（zhengsu_hedui）把你初步答案里的证素核对一遍。'

VERIFY_NA_FIXED = '证素核对：本题要从一批证型里选出一个，不核对证素。请用病证分型查询（bingzheng_fenxing）查这个病的证候分型，在其中定证。'

# Tool replies that start with one of these carry no knowledge and are not passed to the answering stage.
NO_INFORMATION = ('诊疗方案里没有查到',
 '参数不对',
 '没有名为',
 '这个工具现在不可用',
 '病证分型查询：本题要定的',
 '证素核对：本题要从',
 '证素核对：你对本题的初步答案里没有',
 '还没有判断题型',
 '病证分型查询：按你的题型判断',
 '证素核对：按你的题型判断',
 '证素核对：本例的病历是整段文字')
