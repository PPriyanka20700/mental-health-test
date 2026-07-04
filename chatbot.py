"""
Mental Health Chatbot
Provides supportive responses and resources for mental health concerns
"""
import re
import random
from datetime import datetime


class MentalHealthChatbot:
    def __init__(self):
        self.user_name = None
        self.conversation_history = []
        self.crisis_keywords = [
            'suicide', 'kill myself', 'want to die', 'end it all',
            'hurt myself', 'self harm', 'no point living', 'better off dead'
        ]
        
        # Response categories
        self.greetings = [
            "Hello! I'm here to listen and support you. How are you feeling today?",
            "Hi there! I'm glad you reached out. What's on your mind?",
            "Welcome! This is a safe space for you to share. How can I help you today?",
            "Hello! Remember, it's okay to not be okay. What would you like to talk about?"
        ]
        
        self.empathy_responses = [
            "I hear you, and your feelings are valid.",
            "That sounds really difficult. I appreciate you sharing that with me.",
            "I understand this is tough for you. You're not alone in feeling this way.",
            "Thank you for trusting me with this. It takes courage to open up.",
            "I can hear how much this is affecting you. Your feelings matter."
        ]
        
        self.anxiety_responses = [
            "Anxiety can feel overwhelming. Have you tried deep breathing exercises? Taking slow, deep breaths can help calm your nervous system.",
            "It's common to feel anxious sometimes. Grounding techniques like the 5-4-3-2-1 method can help - name 5 things you see, 4 you can touch, 3 you hear, 2 you smell, and 1 you taste.",
            "Anxiety is your body's way of trying to protect you, even when it feels excessive. What specific situations trigger your anxiety?",
            "Remember that anxiety is temporary. This feeling will pass. Would you like to talk about what's making you anxious right now?"
        ]
        
        self.depression_responses = [
            "I'm sorry you're feeling this way. Depression can make everything feel heavy and difficult. You don't have to carry this alone.",
            "It takes strength to keep going when you're feeling depressed. Small steps are still progress. What's one small thing you could do today for yourself?",
            "Your feelings of depression are real and important. Have you been able to talk to anyone in your life about how you're feeling?",
            "Remember that depression is a medical condition, not a personal failure. Seeking help is a sign of strength, not weakness."
        ]
        
        self.stress_responses = [
            "Stress can really take a toll on us. What's the main source of stress for you right now?",
            "When we're stressed, it's easy to forget to take care of ourselves. Have you been eating well, sleeping enough, and taking breaks?",
            "Sometimes breaking big stressors into smaller, manageable pieces can help. What's one thing you could tackle today?",
            "Stress affects our body and mind. Exercise, even a short walk, can help reduce stress hormones. Have you been able to move your body lately?"
        ]
        
        self.positive_responses = [
            "That's wonderful to hear! What's contributing to these positive feelings?",
            "I'm glad you're having a good moment. It's important to acknowledge and celebrate these times.",
            "That's great! What practices or activities help you maintain this positive mindset?",
            "It's lovely to hear you're doing well. Remember these good moments during harder times."
        ]
        
        self.coping_strategies = [
            "Here are some coping strategies that might help:\n• Deep breathing: Breathe in for 4 counts, hold for 4, out for 4, hold for 4\n• Progressive muscle relaxation: Tense and release each muscle group\n• Journaling: Write down your thoughts and feelings\n• Exercise: Even a 10-minute walk can boost your mood\n• Connect with others: Reach out to a friend or family member",
            "Self-care is important. Consider:\n• Getting enough sleep (7-9 hours)\n• Eating regular, nutritious meals\n• Limiting caffeine and alcohol\n• Taking breaks from social media\n• Doing something you enjoy, even for 15 minutes",
            "Mindfulness practices can help:\n• Meditation apps like Headspace or Calm\n• Body scan meditation\n• Focusing on the present moment\n• Accepting thoughts without judgment\n• Grounding exercises"
        ]
        
        self.resources = [
            "If you're struggling, please consider reaching out to professional help:\n• National Suicide Prevention Lifeline: 988 (US)\n• Crisis Text Line: Text HOME to 741741\n• Your local emergency services: 911 or 999\n• Mental health professionals in your area",
            "Support is available. You can:\n• Talk to a mental health professional\n• Contact a helpline\n• Reach out to trusted friends or family\n• Join a support group\n• Speak with your doctor about mental health resources"
        ]
        
        self.encouragement = [
            "You're stronger than you know. Every step forward, no matter how small, is progress.",
            "This too shall pass. You've overcome difficult times before, and you can do it again.",
            "Be gentle with yourself. Healing isn't linear, and that's okay.",
            "You matter, and your well-being is important. Don't give up on yourself.",
            "There is hope, even when you can't see it right now. Better days are ahead."
        ]
        
        self.goodbye_responses = [
            "Take care of yourself. Remember, I'm here whenever you need to talk.",
            "Please reach out again if you need support. You're not alone.",
            "Be kind to yourself today. Sending you positive thoughts.",
            "Remember that seeking help is a strength. Take care and stay safe."
        ]
    
    def detect_crisis(self, text):
        """Check if user is in crisis"""
        text_lower = text.lower()
        for keyword in self.crisis_keywords:
            if keyword in text_lower:
                return True
        return False
    
    def get_response(self, user_input):
        """Generate appropriate response based on user input"""
        self.conversation_history.append({
            'user': user_input,
            'timestamp': datetime.now().isoformat()
        })
        
        text_lower = user_input.lower()
        
        # Check for crisis
        if self.detect_crisis(user_input):
            response = self.get_crisis_response()
            self.conversation_history.append({'bot': response, 'timestamp': datetime.now().isoformat()})
            return response
        
        # Check for greetings
        if re.search(r'\b(hi|hello|hey|greetings)\b', text_lower):
            response = random.choice(self.greetings)
            self.conversation_history.append({'bot': response, 'timestamp': datetime.now().isoformat()})
            return response
        
        # Check for goodbye
        if re.search(r'\b(bye|goodbye|see you|quit|exit)\b', text_lower):
            response = random.choice(self.goodbye_responses)
            self.conversation_history.append({'bot': response, 'timestamp': datetime.now().isoformat()})
            return response
        
        # Check for anxiety keywords
        anxiety_keywords = ['anxious', 'anxiety', 'worried', 'panic', 'nervous', 'fear', 'scared']
        if any(keyword in text_lower for keyword in anxiety_keywords):
            response = random.choice(self.anxiety_responses)
            self.conversation_history.append({'bot': response, 'timestamp': datetime.now().isoformat()})
            return response
        
        # Check for depression keywords
        depression_keywords = ['depressed', 'depression', 'sad', 'hopeless', 'empty', 'worthless', 'unhappy']
        if any(keyword in text_lower for keyword in depression_keywords):
            response = random.choice(self.depression_responses)
            self.conversation_history.append({'bot': response, 'timestamp': datetime.now().isoformat()})
            return response
        
        # Check for stress keywords
        stress_keywords = ['stressed', 'stress', 'overwhelmed', 'pressure', 'burnout', 'exhausted']
        if any(keyword in text_lower for keyword in stress_keywords):
            response = random.choice(self.stress_responses)
            self.conversation_history.append({'bot': response, 'timestamp': datetime.now().isoformat()})
            return response
        
        # Check for help/coping requests (check before positive keywords)
        help_keywords = ['help', 'cope', 'strategy', 'advice', 'suggestion', 'what should i do', 'suggest', 'tips', 'how can i', 'how to']
        if any(keyword in text_lower for keyword in help_keywords):
            response = random.choice(self.coping_strategies)
            self.conversation_history.append({'bot': response, 'timestamp': datetime.now().isoformat()})
            return response
        
        # Check for positive keywords
        positive_keywords = ['happy', 'good', 'great', 'better', 'positive', 'excited', 'grateful']
        if any(keyword in text_lower for keyword in positive_keywords):
            response = random.choice(self.positive_responses)
            self.conversation_history.append({'bot': response, 'timestamp': datetime.now().isoformat()})
            return response
        
        # Check for resource requests
        resource_keywords = ['resource', 'helpline', 'support', 'professional', 'therapy']
        if any(keyword in text_lower for keyword in resource_keywords):
            response = random.choice(self.resources)
            self.conversation_history.append({'bot': response, 'timestamp': datetime.now().isoformat()})
            return response
        
        # Default empathetic response
        response = random.choice(self.empathy_responses)
        self.conversation_history.append({'bot': response, 'timestamp': datetime.now().isoformat()})
        return response
    
    def get_crisis_response(self):
        """Get immediate crisis response"""
        return ("I'm concerned about what you're sharing. Please reach out for help immediately:\n\n"
                "🚨 National Suicide Prevention Lifeline: 988 (US)\n"
                "🚨 Crisis Text Line: Text HOME to 741741\n"
                "🚨 Emergency Services: 911 or 999\n\n"
                "You don't have to go through this alone. There are people who want to help you. "
                "Please consider reaching out to a mental health professional, a trusted adult, "
                "or a crisis hotline right now. Your life matters.")
    
    def get_encouragement(self):
        """Get random encouragement message"""
        return random.choice(self.encouragement)
    
    def get_conversation_summary(self):
        """Get summary of conversation"""
        return len(self.conversation_history)


if __name__ == "__main__":
    # Interactive chat mode
    print("=" * 50)
    print("Mental Health Chatbot")
    print("=" * 50)
    print("Type 'quit' to exit\n")
    
    chatbot = MentalHealthChatbot()
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print(chatbot.get_response(user_input))
            break
        
        response = chatbot.get_response(user_input)
        print(f"\nBot: {response}\n")
