from typing import TypedDict

class Person(TypedDict):
  name: str
  age: int

new_person: Person = {'name': 'Harsh', 'age': 26 }
new_person_2: Person = {'name': 'Harsh', 'age': "26" }

print(new_person, new_person_2)