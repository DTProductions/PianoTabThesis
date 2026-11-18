from transformers import AutoTokenizer
from research.analysis.integration.results_provider import ResultsProvider

RESULTS_PROVIDER = ResultsProvider()

def html_markdown_token_comparison(model: str, element_count: int):
    tokenizer = AutoTokenizer.from_pretrained(model)

    train_df = RESULTS_PROVIDER.dataset.get_train_split(fold=0, quantized=False)
    train_df = train_df.head(element_count)

    markdown_table = train_df.to_markdown()
    html_table = train_df.to_html()

    markdown_token_count = len(tokenizer.encode(markdown_table, add_special_tokens=False))
    html_token_count = len(tokenizer.encode(html_table, add_special_tokens=False))
    html_relative_to_markdown = ((html_token_count - markdown_token_count) / markdown_token_count) * 100

    print("-"*25 + f" {model} " + "-"*25)
    print(f"Number of elements: {element_count}")
    print(f"Markdown table: {markdown_token_count} tokens")
    print(f"HTML table: {html_token_count} tokens")
    print(f"HTML relative to Markdown: {html_relative_to_markdown:+.2f}%")

if __name__ == "__main__":
    html_markdown_token_comparison("google/gemma-2-2b-it", 4000)
    html_markdown_token_comparison("google/gemma-2-2b-it", 3000)
    html_markdown_token_comparison("google/gemma-2-2b-it", 2000)
    html_markdown_token_comparison("google/gemma-2-2b-it", 1000)
    html_markdown_token_comparison("google/gemma-2-2b-it", 10)

    html_markdown_token_comparison("Qwen/Qwen3-4B-Instruct-2507", 4000)
    html_markdown_token_comparison("Qwen/Qwen3-4B-Instruct-2507", 3000)
    html_markdown_token_comparison("Qwen/Qwen3-4B-Instruct-2507", 2000)
    html_markdown_token_comparison("Qwen/Qwen3-4B-Instruct-2507", 1000)
    html_markdown_token_comparison("Qwen/Qwen3-4B-Instruct-2507", 10)

    html_markdown_token_comparison("mistralai/Mistral-7B-Instruct-v0.2", 4000)
    html_markdown_token_comparison("mistralai/Mistral-7B-Instruct-v0.2", 3000)
    html_markdown_token_comparison("mistralai/Mistral-7B-Instruct-v0.2", 2000)
    html_markdown_token_comparison("mistralai/Mistral-7B-Instruct-v0.2", 1000)
    html_markdown_token_comparison("mistralai/Mistral-7B-Instruct-v0.2", 10)