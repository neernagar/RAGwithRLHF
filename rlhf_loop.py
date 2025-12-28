def optimize_prompt(base_prompt, reward):
    if reward < 0:
        return base_prompt + "\nPlease provide a clearer and more concise answer."
    return base_prompt
