from pydantic import BaseModel, EmailStr, Field
from typing import Optional

class Student(BaseModel):
  name : str
  age : int = 22
  Gender : Optional[str] = None
  email: EmailStr
  cgpa: float = Field(gt=0, lt=10, default=5, description='This is the cumilative score of the student')

new_student = {'name': "harsh",'age': '23','Gender': 'Male', 'email': 'ab@gmail.com', 'cgpa':6}

student = Student(**new_student)

print(student)
print(student.age)

student_dict = dict(student)

print(student_dict['age'])

student_json = student.model_dump_json()

print(student_json)