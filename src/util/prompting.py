
import discord

def contextualize_news(input: str) -> str:
    return f'I just read on the news: {input}\nI would say:'

def contextualize_prompt(input: str) -> str:
    return f'Someone said: {input}\nI replied:'

def contextualize_prompt_for_convo(name: str, input: str) -> str:
    # Use 4chan/Inf style >
    return f'{name}> {input.strip()}' # Strip = looks better because the design is such that it's visible in UI

def contextualize_inject(injected: str, contextualized_prompt: str) -> str:
    return f"I thought: {injected}\n{contextualized_prompt}"

# e.g. [Title / Desc] [Title2 / Desc2] This is a message.
def get_content_with_embeds(m: discord.Message):
    return m.content if len(m.embeds) <= 0 \
            else ' '.join(['[' + (e.title or '') + ' / ' + (e.description or '') + ']' 
                           for e in m.embeds if e.title or e.description]) + ' ' + m.content


# Not working on special tokens anymore

#def contextualize_prompt2(input: str) -> str:
#    return f'{input}\n<|me|>I replied: someone said to me: {input}. my response: '
#    #return f'<|other|>someone said: {input}\n<|me|>I replied: someone was saying: {input}. I think '
#
#def contextualize_context2(input: str, contextualized_prompt: str) -> str:
#    # e.g. '<|me|>I replied: Otter rant, including 1 newline most.\n<|other|>Someone said: Question for you?\n<|me|>I replied:'
#    r = f'<|me|>I replied: {input}\n{contextualized_prompt}'
#    print('[Fully contextualized]', r)
#    return r
