from search import search_prompt


def main():
    chain = search_prompt()

    if not chain:
        print("Could not start the chat. Check initialization errors.")
        return

    print("RAG chat started. Type 'exit' or 'quit' to stop.\n")

    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        try:
            answer = chain.invoke(question)
        except Exception as exc:
            print(f"\nError processing question: {exc}\n")
            continue

        print(f"\nAssistant: {answer}\n")


if __name__ == "__main__":
    main()
