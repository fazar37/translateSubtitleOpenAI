Install openai using `pip3 install openai`

You need to require an api key if you want to use the ChatGpt translator. If you have an openai account, you can create an api key (https://platform.openai.com/account/api-keys).

set the `OPENAI_API_KEY` with your api_key using `export OPENAI_API_KEY="your_API_KEY"` in Linux environment.

run the program using

`python3 openai_translate.py input_english.srt output_persian.srt
--delay 0.1
--model gpt-4.1-mini
--batch-size 50
`
