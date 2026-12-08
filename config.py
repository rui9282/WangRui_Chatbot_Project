# Configuration file for MoodOracleBot

class BotConfig:
    """Configuration parameters for the MoodOracleBot"""

    # Model Configuration
    LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # Response Length Configuration (optimized for CPU performance)
    SHORT_RESPONSE_THRESHOLD = 20
    MEDIUM_RESPONSE_THRESHOLD = 50
    SHORT_MAX_TOKENS = 50      # Reduced from 80 for faster response
    MEDIUM_MAX_TOKENS = 80     # Reduced from 120
    LONG_MAX_TOKENS = 100      # Reduced from 150

    # Conversation Configuration
    NAME_USAGE_PROBABILITY = 0.3
    SUGGESTION_PROBABILITY = 0.4
    MAX_HISTORY = 8

    # LLM Parameters
    DEFAULT_TEMPERATURE = 0.7
    DEFAULT_TOP_P = 0.9
    DIVINATION_TEMPERATURE = 0.8  # Higher creativity for divination
    EMOTIONAL_TEMPERATURE = 0.6   # Lower for emotional support

    # Topic Detection Keywords
    LOVE_KEYWORDS_EN = ["love", "relationship", "partner", "girlfriend", "boyfriend", "dating", "breakup", "marriage"]
    CAREER_KEYWORDS_EN = ["job", "work", "career", "project", "money", "deadline", "boss", "colleague", "salary", "promotion"]

    LOVE_KEYWORDS_ZH = ["女朋友", "男朋友", "恋爱", "感情", "分手", "表白", "约会", "婚姻", "伴侣", "喜欢", "暗恋"]
    CAREER_KEYWORDS_ZH = ["工作", "老板", "同事", "加班", "升职", "跳槽", "项目", "钱", "薪水", "公司", "职场"]

    # Knowledge Base Paths
    DIVINATION_KNOWLEDGE_PATH = "knowledge_cn.csv"
    EMOTIONAL_KNOWLEDGE_PATH = "emotional_knowledge.csv"

    # Mood Tracking
    ENABLE_MOOD_TRACKING = True
    MOOD_HISTORY_SIZE = 10