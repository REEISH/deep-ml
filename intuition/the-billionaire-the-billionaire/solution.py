def typical_person(salaries):
    # salaries: one number per person in the room, in thousands
    # return the salary of a typical person
    salary = sorted(salaries)
    if len(salary)%2 == 1:
        return salary[len(salary)//2]
    else:
        return 0.50*salary[len(salary)//2] + 0.50*salary[len(salary)//2 - 1]
