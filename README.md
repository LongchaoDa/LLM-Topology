# LLM-Topology



1. go to DirectQuery.py, set your api.json:

# Set API....
`config_file = "api.json"`

2. set the dataset to use:

`dataset_loader = DatasetLoader('datasets/boolq_train.json', limit=50)`

3. set your saving of the collected responses:

find the comment: `#TODO: un-comment if you wanna save the collected responses.`

4. execute the query process

run `python DirectQuery.py`

