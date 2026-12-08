import random
import csv
import json
import time
import os

# Enable hf_transfer for faster model downloads
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

from config import BotConfig

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
#from sklearn.feature_extraction.text import TfidfVectorizer
#from sklearn.metrics.pairwise import cosine_similarity

def detect_lang(text: str) -> str:
    """
    Detect the language of the input text.

    Args:
        text: The input string to analyze

    Returns:
        'zh' if Chinese characters are detected, 'en' otherwise
    """
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":  # Check if character is in Chinese Unicode range
            return 'zh'
    return 'en'

class MoodOracleBot:
    """
    A bilingual emotional support chatbot that combines sentiment analysis,
    emotional support, and divination-style guidance.

    The bot can:
    - Detect user's sentiment and emotional state
    - Provide empathetic emotional support responses
    - Offer divination-style guidance based on traditional wisdom
    - Support both English and Chinese conversations
    """

    def __init__(self,
                 knowledge_path=None,
                 emotional_knowledge_path=None):
        """
        Initialize the MoodOracleBot with knowledge bases and models.

        Args:
            knowledge_path: Path to the divination knowledge CSV file
            emotional_knowledge_path: Path to the emotional support knowledge CSV file
        """
        # Use config values if paths not provided
        if knowledge_path is None:
            knowledge_path = BotConfig.DIVINATION_KNOWLEDGE_PATH
        if emotional_knowledge_path is None:
            emotional_knowledge_path = BotConfig.EMOTIONAL_KNOWLEDGE_PATH

        # Sentiment analysis for English text
        self.analyzer = SentimentIntensityAnalyzer()

        # User state tracking
        self.user_name = None
        self.last_mood = None
        self.last_topic = None
        self.conversation_count = 0
        self.last_lang = None
        self.mood_history = []  # Track user's mood over time

        # Command keywords for intent detection
        self.exit_commands = ["quit", "exit", "bye", "再见", "拜拜", "退出"]
        self.crisis_words = ["suicide", "kill myself", "self-harm", "self harm", "自杀", "轻生"]
        self.venting_keywords_en = ["tired", "exhausted", "sad", "depressed", "anxious",
                                    "angry", "upset", "overwhelmed", "stressed"]
        self.venting_keywords_zh = ["累", "好烦", "烦死", "难过", "抑郁", "焦虑", "崩溃", "想哭"]

        # Knowledge base storage for divination
        self.zh_meta = None  # Chinese metadata
        self.en_meta = None  # English metadata
        self.zh_embs = None  # Chinese embeddings
        self.en_embs = None  # English embeddings

        # Embedding model for semantic search
        self.embed_model = SentenceTransformer(BotConfig.EMBED_MODEL)

        # Emotional support knowledge base
        self.em_meta_zh = None  # Chinese emotional support metadata
        self.em_meta_en = None  # English emotional support metadata
        self.em_embs_zh = None  # Chinese emotional support embeddings
        self.em_embs_en = None  # English emotional support embeddings

        # Load knowledge bases
        self.load_knowledge(knowledge_path)
        self.load_emotional_knowledge(emotional_knowledge_path)

        # Language model initialization (lazy loading)
        self.lm_model = None
        self.lm_tokenizer = None
        self.lm_device = "cuda" if torch.cuda.is_available() else "cpu"

        # Conversation history management
        self.chat_history = []
        self.max_history = BotConfig.MAX_HISTORY

    def remember_and_return(self, reply: str):
        """
        Store bot's reply in conversation history and return it.

        Args:
            reply: The bot's response text

        Returns:
            The same reply string
        """
        self.chat_history.append({"role": "assistant", "content": reply})
        return reply

    def reset_conversation(self):
        """Reset conversation state for a new chat session"""
        self.chat_history = []
        self.user_name = None
        self.last_mood = None
        self.last_topic = None
        self.conversation_count = 0
        self.last_lang = None
        self.mood_history = []

    def detect_intent(self, text: str) -> str:
        """
        Classify user's intent based on their input text.

        Args:
            text: User's input message

        Returns:
            "exit" - user wants to end conversation
            "venting" - user is expressing emotional distress
            "divination" - user wants fortune-telling/guidance
            "small_talk" - general conversation
        """
        lower = text.lower()

        # Check for exit commands
        if any(cmd in lower for cmd in self.exit_commands):
            return "exit"

        # Check for crisis keywords (prioritize safety)
        if any(w in lower for w in self.crisis_words):
            return "venting"

        # Check for explicit divination requests
        if "reading" in lower or "fortune" in lower or "tarot" in lower:
            return "divination"

        if self.is_divination_question(text):
            return "divination"

        # Check for emotional venting keywords
        if any(k in lower for k in self.venting_keywords_en) or \
                any(k in text for k in self.venting_keywords_zh):
            return "venting"

        return "small_talk"

    def _load_lm(self):
        start = time.time_ns()

        if self.lm_model is not None:
            return
        checkpoint = BotConfig.LLM_MODEL
        print(f"Loading {checkpoint} from HuggingFace... (first time may take a while)")
        self.lm_tokenizer = AutoTokenizer.from_pretrained(checkpoint)

        self.lm_model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            low_cpu_mem_usage=True,     # Reduce memory usage
        ).to(self.lm_device)

        if self.lm_device == "cpu":
            self.lm_model = self.lm_model.float()

        self.lm_model.eval()
        print(f"{checkpoint} loaded successfully")

        end = time.time_ns()

        time_difference_ns = end - start
        nanosecs_per_sec = 1e9
        time_difference_secs = time_difference_ns / nanosecs_per_sec
        print(f"took {time_difference_secs} seconds to load model")

    def call_llm(self, system_prompt: str, user_content: str,
                 max_new_tokens: int = 200, use_history=True) -> str:
        self._load_lm()

        messages = [
            {"role": "system", "content": system_prompt},
        ]

        if use_history:
            for item in self.chat_history[-self.max_history:]:
                messages.append(item)

        messages.append({"role": "user", "content": user_content})

        text = self.lm_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        model_inputs = self.lm_tokenizer(
            [text],
            return_tensors="pt"
        ).to(self.lm_device)

        with torch.no_grad():
            generated_ids = self.lm_model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=BotConfig.DEFAULT_TEMPERATURE,
                top_p=BotConfig.DEFAULT_TOP_P,
            )

        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = self.lm_tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]

        return response.strip()

    def call_llm_json(self, system_prompt: str, user_content: str,
                      max_new_tokens: int = 250):
        raw = self.call_llm(system_prompt, user_content, max_new_tokens=max_new_tokens)

        try:
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                raw_json = raw[start:end + 1]
            else:
                raw_json = raw

            data = json.loads(raw_json)
            return data
        except Exception:
            return None

    def _to_text(self, value) -> str:
        if value is None:
            return ""
        if isinstance(value, list):
            return "\n".join(str(v) for v in value)
        return str(value)

    def _to_list(self, value):
        if value is None:
                return []
        if isinstance(value, list):
                return [str(v) for v in value]
        return [str(value)]

    def load_knowledge(self, csv_path:str):
        zh_texts = []
        zh_meta = []
        en_texts = []
        en_meta = []

        try:
            with open(csv_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    text_zh = row["text_zh"].strip()
                    text_en = row["text_en"].strip()

                    base_meta = {
                        "id": row["id"],
                        "source": row["source"],
                        "chapter": row["chapter"],
                        "tags": row["tags"],

                    }

                    if text_zh:
                        zh_texts.append(text_zh)
                        m = base_meta.copy()
                        m["text_zh"] = text_zh
                        zh_meta.append(m)

                    if text_en:
                        en_texts.append(text_en)
                        m = base_meta.copy()
                        m["text_en"] = text_en
                        en_meta.append(m)
        except FileNotFoundError:
            print(f"[warn] divination knowledge file not found: {csv_path}")
            return

        self.zh_meta = zh_meta if zh_meta else None
        self.en_meta = en_meta if en_meta else None

        if zh_texts:
            self.zh_embs = self.embed_model.encode(zh_texts, convert_to_numpy=True)
        if en_texts:
            self.en_embs = self.embed_model.encode(en_texts, convert_to_numpy=True)

        print(f"[info] divination knowledge loaded: zh={len(zh_texts)}, en={len(en_texts)}")


    def retrieve_from_knowledge(self, query: str, lang: str = "en", top_k: int = 3):
        if lang == "zh" and self.zh_embs is not None and self.zh_meta is not None:
            q_vec = self.embed_model.encode([query], convert_to_numpy=True)
            sims = cosine_similarity(q_vec, self.zh_embs)[0]
            top_idx = sims.argsort()[::-1][:top_k]
            results = []
            for i in top_idx:
                results.append(
                    {
                        "score": float(sims[i]),
                        **self.zh_meta[i],
                    }
                )
            return results

        if lang == "en" and self.en_embs is not None and self.en_meta is not None:
            q_vec = self.embed_model.encode([query], convert_to_numpy=True)
            sims = cosine_similarity(q_vec, self.en_embs)[0]
            top_idx = sims.argsort()[::-1][:top_k]
            results = []
            for i in top_idx:
                results.append(
                    {
                        "score": float(sims[i]),
                        **self.en_meta[i],
                    }
                )
            return results

        return []

    def load_emotional_knowledge(self, csv_path: str):
        zh_texts, zh_meta = [], []
        en_texts, en_meta = [], []

        try:
            with open(csv_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    base = {
                        "id": row["id"],
                        "topic": row["topic"],
                        "tags": row["tags"],
                    }
                    text_zh = row["text_zh"].strip()
                    text_en = row["text_en"].strip()

                    if text_zh:
                        m = base.copy()
                        m["text_zh"] = text_zh
                        zh_meta.append(m)
                        zh_texts.append(text_zh)

                    if text_en:
                        m = base.copy()
                        m["text_en"] = text_en
                        en_meta.append(m)
                        en_texts.append(text_en)
        except FileNotFoundError:
            print(f"[warn] emotional knowledge file not found: {csv_path}")
            return

        if zh_texts:
            self.em_embs_zh = self.embed_model.encode(zh_texts, convert_to_numpy=True)
            self.em_meta_zh = zh_meta

        if en_texts:
            self.em_embs_en = self.embed_model.encode(en_texts, convert_to_numpy=True)
            self.em_meta_en = en_meta

        print(f"[info] emotional knowledge loaded: zh={len(zh_texts)}, en={len(en_texts)}")

    def retrieve_emotional_support(self, query: str, lang: str = "zh", top_k: int = 3):
        if self.embed_model is None:
            return []

        q_vec = self.embed_model.encode([query], convert_to_numpy=True)

        if lang == "zh" and self.em_embs_zh is not None:
            sims = cosine_similarity(q_vec, self.em_embs_zh)[0]
            idx = sims.argsort()[::-1][:top_k]
            return [{**self.em_meta_zh[i], "score": float(sims[i])} for i in idx]

        if lang == "en" and self.em_embs_en is not None:
            sims = cosine_similarity(q_vec, self.em_embs_en)[0]
            idx = sims.argsort()[::-1][:top_k]
            return [{**self.em_meta_en[i], "score": float(sims[i])} for i in idx]

        return []

    def emotional_chat(self, text: str, lang: str, mood: str) -> str:
        self.conversation_count += 1

        mood_trend = self.track_mood_trend()

        current_topic = self.detect_topic(text)
        topic_continuation = (self.last_topic == current_topic and
                            self.conversation_count > 2 and
                            current_topic != "general")
        self.last_topic = current_topic

        user_length = len(text)
        if user_length < BotConfig.SHORT_RESPONSE_THRESHOLD:
            max_tokens = BotConfig.SHORT_MAX_TOKENS
            sentences_zh = "1-2句"
            sentences_en = "1-2 sentences"
        elif user_length < BotConfig.MEDIUM_RESPONSE_THRESHOLD:
            max_tokens = BotConfig.MEDIUM_MAX_TOKENS
            sentences_zh = "2-3句"
            sentences_en = "2-3 sentences"
        else:
            max_tokens = BotConfig.LONG_MAX_TOKENS
            sentences_zh = "3-4句"
            sentences_en = "3-4 sentences"

        results = self.retrieve_emotional_support(text, lang=lang, top_k=2)

        if lang == "zh":
            support_block = ""
            for r in results:
                line = r.get("text_zh", "")
                tags = r.get("tags", "")
                support_block += f"【候选安慰句】{line}（标签：{tags}）\n"

            openings = ["嗯...", "嗯嗯，", "听你这么说，", "", "唔，", "诶，"]
            random_opening = random.choice(openings)

            use_name = random.random() < BotConfig.NAME_USAGE_PROBABILITY and self.user_name
            name_hint = f"你可以偶尔叫ta「{self.user_name}」，但不要每次都叫。" if self.user_name else ""

            topic_hint = ""
            if topic_continuation:
                topic_names = {"love": "感情", "career": "工作"}
                topic_hint = f"\n（用户之前也提到过{topic_names.get(current_topic, current_topic)}相关的事，你可以自然地承接话题）"

            mood_trend_hint = ""
            if mood_trend == "declining":
                mood_trend_hint = "\n【重要】用户最近3次对话都很消极，情绪在下降。请给予更多关心和温暖，语气更温柔一些。"
            elif mood_trend == "improving":
                mood_trend_hint = "\n【提示】用户的情绪在好转！可以适当表达欣慰，鼓励ta继续保持。"

            system_prompt = (
                f"你是{self.user_name if self.user_name else '用户'}的好朋友，ta心情不好想找你聊聊。\n"
                "像真正的朋友一样，用最自然的口语回应ta。\n\n"
                "回复要求：\n"
                f"- 用{sentences_zh}，像发微信一样自然\n"
                f"- 可以用「{random_opening}」这样的语气词开头\n"
                "- 偶尔用省略号（...）表示停顿\n"
                "- 不要用任何编号、列表、步骤词（首先/其次/第一/第二）\n"
                "- 不要提占卜、预测相关的词\n"
                "- 最后用简短问题邀请ta继续说\n"
                f"{name_hint}{topic_hint}{mood_trend_hint}"
            )

            user_content = (
                f"【用户情绪】{mood}\n"
                f"【用户说】{text}\n\n"
                f"【可以参考的安慰句】：\n{support_block}\n\n"
                f"现在请你像朋友一样回复ta，{sentences_zh}，自然口语化。"
            )
        else:
            support_block = ""
            for r in results:
                line = r.get("text_en", "")
                tags = r.get("tags", "")
                support_block += f"[candidate support] {line} (tags: {tags})\n"

            openings_en = ["Mm...", "Yeah,", "I hear you,", "", "Ah,", "Oh,"]
            random_opening_en = random.choice(openings_en)

            name_hint_en = f"You can occasionally use their name \"{self.user_name}\" (but not every time)." if self.user_name else ""

            topic_hint_en = ""
            if topic_continuation:
                topic_hint_en = f"\n(User mentioned {current_topic} before, you can naturally follow up on that topic)"

            system_prompt = (
                f"You're chatting with your friend {self.user_name if self.user_name else 'someone'} who's going through a tough time.\n"
                "Reply like a real friend - warm, natural, and conversational.\n\n"
                "Guidelines:\n"
                f"- Keep it natural and brief ({sentences_en})\n"
                f"- You can start with '{random_opening_en}' or similar\n"
                "- Use contractions (I'm, you're, that's) to sound natural\n"
                "- You can use '...' to show you're thinking\n"
                "- End with a short, gentle question\n"
                "- Never use lists, numbers, or bullet points\n"
                "- Don't mention divination or fortune-telling\n"
                "- Never use words like 'reflect', 'reflection', 'reflecting'\n"
                f"{name_hint_en}{topic_hint_en}"
            )

            # Sometimes suggest, sometimes don't
            give_suggestion = random.random() < BotConfig.SUGGESTION_PROBABILITY
            suggestion_text = ""
            if give_suggestion:
                suggestion_text = "If it feels natural, you may offer one small, gentle suggestion. "
            else:
                suggestion_text = "Don't give suggestions in this reply. Just respond with empathy. "

            user_content = (
                f"[User mood] {mood}\n"
                f"[User said] {text}\n\n"
                f"[Support lines you can draw inspiration from:]\n{support_block}\n\n"
                f"Write {sentences_en} in natural, conversational English.\n"
                "Acknowledge their feeling warmly, then end with a short question.\n"
                f"{suggestion_text}\n"
            )

        reply = self.call_llm(system_prompt, user_content, max_new_tokens=max_tokens)
        bad_words = ["reflecting on", "reflect on", "reflection", "reflecting", "reflect"]
        cleaned = reply
        for w in bad_words:
            cleaned = cleaned.replace(w, "thinking about")
            cleaned = cleaned.replace(w.capitalize(), "Thinking about")

        reply = cleaned
        low = reply.lower()
        bad_patterns_en = [
            "i can't assist with that",
            "i cannot assist with that",
            "i am just an ai language model",
            "as an ai",
        ]
        bad_patterns_zh = [
            "抱歉",
            "对不起",
            "无法继续",
            "不能继续",
            "无法回答",
            "不太明白你在说什么",
            "听不懂你在说什么",
            "换个话题",
            "我只是一个",
            "作为一个ai",
            "作为语言模型",
        ]
        if any(p in low for p in bad_patterns_en) or any(p in reply for p in bad_patterns_zh) or len(reply) < 4:
            if lang == "zh":
                return (
                    "我大概能感觉到，你现在心里真的不太舒服，这种状态其实挺辛苦的。"
                    "不用急着把自己打起精神，你可以慢慢跟我说说，最近最压在你心上的那一件事是什么？"
                )
            else:
                return (
                    "It really sounds like things have been heavy for you, and that’s not easy to carry alone. "
                    "If you’d like, you can tell me a bit more about what’s been weighing on you the most lately."
                )

        return reply

    def _detect_chinese_sentiment(self, text: str) -> str:
        """Detect sentiment for Chinese text using keyword matching"""
        positive_words = ["开心", "高兴", "快乐", "幸福", "满足", "感恩", "喜欢", "爱", "棒",
                         "好", "不错", "顺利", "成功", "兴奋", "激动", "期待", "希望", "舒服", "满意"]
        negative_words = ["难过", "伤心", "痛苦", "抑郁", "焦虑", "担心", "害怕", "累", "烦躁",
                         "烦", "烦死", "烦恼", "很烦", "好烦", "烦人", "崩溃", "失望", "绝望", "孤独", "寂寞", "想哭",
                         "压力", "疲惫", "迷茫", "无助", "糟糕", "糟", "差", "恨", "讨厌", "不爽",
                         "郁闷", "难受", "不开心", "不舒服", "生气", "愤怒", "气死", "委屈"]

        pos_count = sum(1 for word in positive_words if word in text)
        neg_count = sum(1 for word in negative_words if word in text)

        if neg_count > pos_count:
            return "negative"
        elif pos_count > neg_count:
            return "positive"
        else:
            return "neutral"

    def detect_sentiment(self, text: str) -> str:
        lang = detect_lang(text)

        if lang == "zh":
            return self._detect_chinese_sentiment(text)
        else:
            scores = self.analyzer.polarity_scores(text)
            c = scores["compound"]
            if c >= 0.4:
                return "positive"
            elif c <= -0.4:
                return "negative"
            else:
                return "neutral"

    def detect_topic(self, text: str) -> str:
        text_lower = text.lower()

        # Use keywords from config
        love_en = BotConfig.LOVE_KEYWORDS_EN
        career_en = BotConfig.CAREER_KEYWORDS_EN
        love_zh = BotConfig.LOVE_KEYWORDS_ZH
        career_zh = BotConfig.CAREER_KEYWORDS_ZH

        # Check for love topic
        if any(w in text_lower for w in love_en) or any(w in text for w in love_zh):
            return "love"

        # Check for career topic
        if any(w in text_lower for w in career_en) or any(w in text for w in career_zh):
            return "career"

        return "general"

    def track_mood_trend(self) -> str:
        """
        Analyze user's mood trend based on recent conversation history

        Returns:
            "declining" - mood is getting worse (3+ consecutive negatives)
            "improving" - mood is getting better (started negative, now positive)
            "stable" - mood is stable or unclear
            "unknown" - not enough data to determine trend
        """
        if len(self.mood_history) < 3:
            return "unknown"

        recent_moods = self.mood_history[-3:]

        # Declining: 3 consecutive negative moods
        if all(m == "negative" for m in recent_moods):
            return "declining"

        # Improving: started negative, now positive
        if len(self.mood_history) >= 2:
            if self.mood_history[-2] == "negative" and self.mood_history[-1] == "positive":
                return "improving"

        # Check for improving trend over longer period
        if len(self.mood_history) >= 3:
            first = self.mood_history[-3]
            last = self.mood_history[-1]
            if first == "negative" and last == "positive":
                return "improving"

        return "stable"

    def is_divination_question(self, text: str) -> bool:
        t_lower = text.lower()
        en_keys = [
            "fortune",
            "luck",
            "future",
            "destiny",
            "should i",
            "am i going to",
            "good time",
            "bad time",
            "love life",
            "relationship",
            "career",
            "job",
            "opportunity",
        ]
        zh_keys = ["运势", "算一算", "占卜", "占卦", "感情", "姻缘", "工作", "事业", "发展", "适不适合", "要不要",
                   "该不该", "未来", "命运", "之后会不会"]

        if any(k in t_lower for k in en_keys):
            return True
        if any(k in text for k in zh_keys):
            return True
        return False
    def is_divination_request(self, text: str) -> bool:
        lower = text.lower()

        keys_en = [
            "reading",
            "fortune",
            "divination",
            "tarot",
            "oracle",
            "future",
            "in the future",
            "Do you want it",
            "Should I do it",
            "should",
            "or not",
            "do you think",
            "perdict",
            "forecast",
        ]

        keys_zh = [
            "占卜",
            "算一卦",
            "算一下",
            "帮我占卜",
            "抽一卦",
            "看一卦",
            "算算运势",
            "看下运势",
            "未来",
            "运势",
            "应不应该",
            "要不要",
            "适不适合",
            "该不该",
            '你觉得',
        ]

        if any(k in lower for k in keys_en):
            return True
        if any(k in text for k in keys_zh):
            return True

        return False


    def get_bot_name(self):
        return "MoodOracle"

    def respond(self, user_input: str) -> str:
        text = user_input.strip()
        lower = text.lower()

        # Check for username first before adding to history
        if self.user_name is None:
            self.user_name = text
            # Detect language from username
            name_lang = detect_lang(self.user_name)

            if name_lang == "zh":
                greeting = f"很高兴认识你，{self.user_name}。我是 MoodOracleBot，你可以跟我聊聊你的心情，或者让我帮你占卜未来某件事情的走向。"
            else:
                greeting = f"Nice to meet you, {self.user_name}. I'm MoodOracleBot. Tell me what's on your mind, and I'll read the signs about something."

            return self.remember_and_return(greeting)

        # Add to history only after username is set
        self.chat_history.append({"role": "user", "content": text})

        intent = self.detect_intent(text)
        if intent == "exit":
            return self.remember_and_return("Thanks for chatting with me. Take care 💛")

        if any(w in lower for w in self.crisis_words):
            return self.remember_and_return(
                "I'm really glad you told me. I'm not a mental health professional, "
                "so I can't give clinical advice, but please consider reaching out to "
                "a trusted person or professional support service in your area."
            )

        lang = detect_lang(text)

        # Check if language switched - if so, clear history to avoid language interference
        if self.last_lang is not None and self.last_lang != lang:
            # Language switched! Clear chat history to prevent LLM from being influenced
            # by previous language's conversation
            self.chat_history = [item for item in self.chat_history
                                if item.get("role") != "user" and item.get("role") != "assistant"]
            print(f"[Language switched from {self.last_lang} to {lang}, cleared chat history]")

        self.last_lang = lang
        mood = self.detect_sentiment(text)
        self.last_mood = mood

        # Track mood over time
        self.mood_history.append(mood)
        if len(self.mood_history) > BotConfig.MOOD_HISTORY_SIZE:
            self.mood_history = self.mood_history[-BotConfig.MOOD_HISTORY_SIZE:]

        if intent in ["venting", "small_talk"] and not self.is_divination_request(text):
            return self.remember_and_return(
                self.emotional_chat(text, lang, mood)
            )

        if intent == "divination" or self.is_divination_question(text):
            if lang == "zh":
                results = self.retrieve_from_knowledge(text, lang="zh", top_k=2)  # Reduced from 3 for speed
                if results:
                    oracles_block = ""
                    for idx, r in enumerate(results, start=1):
                        oracles_block += (
                            f"【卦象{idx}】{r['text_zh']}\n"
                            f"来源：{r['source']} · {r['chapter']}（标签：{r['tags']}）\n\n"
                        )

                    system_prompt = (
                        "你是一位温柔、不夸大其词的东方占卜师，"
                        "会结合传统卦象的象意，用现代、口语化的中文给出安抚性的建议。"
                        "你不会吓唬用户，也不会做绝对性的预言。"
                        "请严格输出 JSON，字段包括：overall, reading, advice（数组）。"
                    )

                    user_content = (
                        f"{oracles_block}"
                        f"【用户情绪】{mood}\n"
                        f"【用户问题】{text}\n\n"
                        "请你根据以上卦象和用户问题，输出一个 JSON，对象结构如下：\n"
                        "{\n"
                        '  "overall": "用一两句完整话总结整体感觉，不要只写一个词，比如“neutral”",\n'
                        '  "reading": "不要直接抄原文，用自己的话向普通人解释这些象意",\n'
                        '  "advice": ["给出2-4条具体但不过度绝对的建议"]\n'
                        "}\n"
                        "不要添加额外字段，不要在 JSON 外输出任何文字。"
                    )

                    data = self.call_llm_json(system_prompt, user_content)

                    if not isinstance(data, dict):
                        best = results[0]
                        return self.remember_and_return(
                            f"[{best['source']} · {best['chapter']}]\n"
                            f"{best['text_zh']}\n"
                            f"（标签：{best['tags']}，情绪：{mood}）"
                        )

                    if data:
                        overall = self._to_text(data.get("overall", "")).strip()
                        reading = self._to_text(data.get("reading", "")).strip()
                        advice_list = self._to_list(data.get("advice", []))

                        # Validate JSON output to detect placeholder text
                        placeholder_indicators = [
                            "用一两句完整话",
                            "用自己的话",
                            "用自己语言",
                            "不要只写一个词",
                            "不要直接抄原文",
                            "总结整体感觉",
                            "解释这些象意",
                            "向普通人解释"
                        ]

                        is_placeholder = (
                            any(indicator in overall for indicator in placeholder_indicators) or
                            any(indicator in reading for indicator in placeholder_indicators) or
                            not overall or not reading  # Empty content is also invalid
                        )

                        if is_placeholder:
                            # Use fallback: return raw knowledge base result
                            best = results[0]
                            return self.remember_and_return(
                                f"[{best['source']} · {best['chapter']}]\n"
                                f"{best['text_zh']}\n"
                                f"（标签：{best['tags']}，情绪：{mood}）"
                            )

                        advice_text = ""
                        for a in advice_list:
                            advice_text += f"- {a}\n"

                        return self.remember_and_return(
                            f"🌓 总体感觉：\n{overall}\n\n"
                            f"🔮 占卜解读：\n{reading}\n\n"
                            f"🌱 建议：\n{advice_text.strip()}"
                        )

                    best = results[0]
                    return self.remember_and_return(
                        f"[{best['source']} · {best['chapter']}]\n"
                        f"{best['text_zh']}\n"
                        f"（标签：{best['tags']}，情绪：{mood}）"
                    )
                else:
                    return self.remember_and_return(
                        "请给我具体的事情，我可以帮你计算未来的走向"
                        "（可以关于事业、爱情、学业、身体健康、财富、家庭、未来、心态、时机）"
                    )

            else:
                results = self.retrieve_from_knowledge(text, lang="en", top_k=2)  # Reduced from 3 for speed
                if results:
                    oracles_block = ""
                    for idx, r in enumerate(results, start=1):
                        oracles_block += (
                            f"[Oracle {idx}] {r['text_en']}\n"
                            f"Source: {r['source']} · {r['chapter']} (tags: {r['tags']})\n\n"
                        )

                    system_prompt = (
                        "You are a calm, gentle divination advisor. "
                        "You combine traditional symbolic insights with modern emotional support. "
                        "You never make absolute promises about the future. "
                        "Output STRICT JSON with fields: overall, reading, advice (list of strings)."
                    )

                    user_content = (
                        f"{oracles_block}"
                        f"[User mood] {mood}\n"
                        f"[User question] {text}\n\n"
                        "Based on the oracles and the user's question, output a JSON object:\n"
                        "{\n"
                        '  \"overall\": \"1-2 sentence summary of the overall feeling\",\n'
                        '  \"reading\": \"2-4 sentences explaining what these symbols might mean for them\",\n'
                        '  \"advice\": [\"2-4 concrete, gentle suggestions\"]\n'
                        "}\n"
                        "Do NOT add extra fields. Do NOT output anything outside the JSON."
                    )

                    data = self.call_llm_json(system_prompt, user_content)
                    if not isinstance(data, dict):
                        best = results[0]
                        return self.remember_and_return(
                            f"[{best['source']} · {best['chapter']}]\n"
                            f"{best['text_en']} "
                            f"(tags: {best['tags']}, mood: {mood})"
                        )

                    if data:
                        overall = self._to_text(data.get("overall", "")).strip()
                        reading = self._to_text(data.get("reading", "")).strip()
                        advice_list = self._to_list(data.get("advice", []))

                        # Validate JSON output to detect placeholder text
                        placeholder_indicators = [
                            "1-2 sentence summary",
                            "summary of the overall feeling",
                            "2-4 sentences explaining",
                            "what these symbols might mean",
                            "2-4 concrete",
                            "gentle suggestions",
                            "explaining what these symbols"
                        ]

                        is_placeholder = (
                            any(indicator in overall.lower() for indicator in placeholder_indicators) or
                            any(indicator in reading.lower() for indicator in placeholder_indicators) or
                            not overall or not reading  # Empty content is also invalid
                        )

                        if is_placeholder:
                            # Use fallback: return raw knowledge base result
                            best = results[0]
                            return self.remember_and_return(
                                f"[{best['source']} · {best['chapter']}]\n"
                                f"{best['text_en']} "
                                f"(tags: {best['tags']}, mood: {mood})"
                            )

                        advice_text = ""
                        for a in advice_list:
                            advice_text += f"- {a}\n"

                        return self.remember_and_return(
                            f"🌓 Overall impression:\n{overall}\n\n"
                            f"🔮 Reading:\n{reading}\n\n"
                            f"🌱 Suggestions:\n{advice_text.strip()}"
                        )

                    best = results[0]
                    return self.remember_and_return(
                        f"[{best['source']} · {best['chapter']}]\n"
                        f"{best['text_en']} "
                        f"(tags: {best['tags']}, mood: {mood})"
                    )

                return self.remember_and_return(
                    "Please tell me a specific situation so I can help you explore how the future might unfold "
                    "(it can be about career, love, studies, health, finances, family, the future in general, your mindset, or timing)."
                )
        return self.remember_and_return(self.emotional_chat(text, lang, mood))

def main():
        bot = MoodOracleBot()
        print(f"{bot.get_bot_name()} is online.")
        print("What's your name?")

        while True:
            user_in = input("You: ")
            bot_out = bot.respond(user_in)
            print("Bot:", bot_out)
            if "Thanks for chatting" in bot_out:
                break

if __name__ == "__main__":
    main()