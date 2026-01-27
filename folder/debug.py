import sys
import os

print("--- DIAGNOSTIC START ---")
print(f"Python Executable: {sys.executable}")

try:
    import langchain
    print(f"LangChain Version: {langchain.__version__}")
    print(f"LangChain File Location: {langchain.__file__}")
except ImportError:
    print("CRITICAL: LangChain not found at all!")
except Exception as e:
    print(f"CRITICAL: Error importing langchain: {e}")

try:
    from langchain.memory import ConversationBufferMemory
    print("SUCCESS: ConversationBufferMemory found!")
except ImportError as e:
    print(f"FAILURE: Memory module missing. Error: {e}")
    # Ας δούμε τι υπάρχει μέσα στο φάκελο του langchain
    try:
        import langchain
        folder = os.path.dirname(langchain.__file__)
        print(f"Contents of langchain folder ({folder}):")
        print(os.listdir(folder))
    except:
        pass

print("--- DIAGNOSTIC END ---")