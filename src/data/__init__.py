##################################################
# REDACTED Usernames

# Key should be hard coded because training data produces the same names 
# Value are the real people it is going to, whenever that opportunity arises, ofc we can tag random people instead
TRAINING_ALIAS_TO_DISCORD_USERNAME = {
    '@redacted': 'redacted',
}
DISCORD_USERNAME_TO_TRAINING_ALIAS = dict([(v, k) for k, v in TRAINING_ALIAS_TO_DISCORD_USERNAME.items()])
