"""Hand-specified synthetic R4 cases. Pure data, independent of Odoo and the model."""
from copy import deepcopy

BASE = {
    'time_in_hospital': 2, 'num_lab_procedures': 2, 'num_medications': 1,
    'number_outpatient': 1, 'number_emergency': 1, 'number_inpatient': 0,
    'number_diagnoses': 1, 'rare_diabetes_medications': 0,
    'age_decade': 60, 'gender_female': 1, 'diabetes_medication': 1,
    'admission_type': 'emergency', 'admission_source': 'emergency_room',
    'diag_1_group': 'diabetes', 'diag_2_group': 'missing', 'diag_3_group': 'missing',
    'max_glu_serum': '>200', 'a1c_result': '>7',
    'med_metformin': 'steady', 'med_repaglinide': 'no', 'med_glimepiride': 'no',
    'med_glipizide': 'no', 'med_glyburide': 'no', 'med_pioglitazone': 'no',
    'med_rosiglitazone': 'no', 'med_insulin': 'no',
}
NO_LABS = dict(num_lab_procedures=0, max_glu_serum='not_measured', a1c_result='not_measured')
NO_DRUG = dict(num_medications=0, diabetes_medication=0, med_metformin='no')
NO_DX = dict(number_diagnoses=0, diag_1_group='missing')
NO_ED = dict(number_emergency=0, admission_type='missing', admission_source='missing')
ADMIT = '2025-01-03T00:00:00Z'
DURING = '2025-01-04T12:00:00Z'
CUT = '2025-01-05T00:00:00Z'
LATE = '2025-01-05T00:00:01Z'
HALF = '2025-01-05T00:00:00.5Z'
OFFSET = '2025-01-04T19:00:00-05:00'
SNOMED = 'http://snomed.info/sct'
SUBJECT = {'reference': 'Patient/person'}


def concept(system, code, display):
    return {'coding': [{'system': system, 'code': code, 'display': display}]}


def encounter(kind, start, end):
    return {'resourceType': 'Encounter', 'status': 'finished' if end else 'in-progress',
            'class': {'system': 'http://terminology.hl7.org/CodeSystem/v3-ActCode', 'code': kind},
            'subject': SUBJECT, 'period': {'start': start, **({'end': end} if end else {})}}


def lab(code, value, unit):
    return {'resourceType': 'Observation', 'subject': SUBJECT, 'encounter': {'reference': 'Encounter/index'},
            'status': 'final', 'effectiveDateTime': DURING, 'issued': DURING,
            'category': [concept('http://terminology.hl7.org/CodeSystem/observation-category',
                                 'laboratory', 'Laboratory')],
            'code': concept('http://loinc.org', code, 'Test'),
            'valueQuantity': {'value': value, 'unit': unit}}


def normal():
    order = {'resourceType': 'MedicationRequest', 'status': 'active', 'intent': 'order',
             'subject': SUBJECT, 'encounter': {'reference': 'Encounter/index'}, 'authoredOn': DURING,
             'medicationReference': {'reference': 'Medication/drug'},
             'reasonReference': [{'reference': 'Condition/dx'}]}
    return {
        'person': {'resourceType': 'Patient', 'gender': 'female', 'birthDate': '1960-05-10'},
        'index': encounter('IMP', ADMIT, CUT),
        'ed': encounter('EMER', '2025-01-01T12:00:00Z', ADMIT),
        'amb': encounter('AMB', '2024-01-04T00:00:00Z', '2024-01-04T00:30:00Z'),
        'dx': {'resourceType': 'Condition', 'subject': SUBJECT, 'encounter': {'reference': 'Encounter/amb'},
               'code': concept(SNOMED, '44054006', 'Diabetes mellitus type 2 (disorder)'),
               'onsetDateTime': '2024-01-04T00:00:00Z', 'recordedDate': '2024-01-04T00:15:00Z'},
        'glucose': lab('2345-7', 250, 'mg/dL'), 'a1c': lab('4548-4', 7.5, '%'),
        'drug': {'resourceType': 'Medication', 'code': concept('http://www.nlm.nih.gov/research/umls/rxnorm',
                                                               '860975', 'Metformin 500 MG')},
        'rx': order, 'repeat': deepcopy(order),
    }


def bundle(resources):
    entries = []
    for key, resource in reversed(list(resources.items())):
        path = resource['resourceType'] + '/' + key
        entries.append({'fullUrl': 'https://example.invalid/fhir/' + path,
                        'resource': dict(resource, id=key),
                        'request': {'method': 'PUT', 'url': path}})
    return {'resourceType': 'Bundle', 'type': 'transaction', 'entry': entries}


def cases():
    """Each delta is a literal expected result. None means blocked before extraction."""
    def case(name, rows, delta=None, eligible=True):
        return name, bundle(rows), {**BASE, **(delta or {})}, eligible

    yield case('normal', normal())
    empty = {k: v for k, v in normal().items() if k in ('person', 'index')}
    yield case('missing', empty, dict(NO_LABS, **NO_DRUG, **NO_DX, **NO_ED, number_outpatient=0), False)
    for key in ('birth', 'open', 'late_patient', 'late_index'):
        rows = normal()
        if key == 'birth':
            del rows['person']['birthDate']
        elif key == 'open':
            rows['index'] = encounter('IMP', ADMIT, None)
        else:
            rows['person' if key == 'late_patient' else 'index']['meta'] = {'lastUpdated': HALF}
        yield key, bundle(rows), None, False

    for name, issue in [('absent', None), ('unknown', None), ('late', LATE), ('half', HALF),
                        ('exact', OFFSET), ('early', DURING), ('amended', DURING), ('edit', DURING),
                        ('effective_half', DURING)]:
        rows = normal()
        for key in ('glucose', 'a1c'):
            if name == 'absent':
                del rows[key]
            elif name == 'unknown':
                del rows[key]['issued']
            else:
                rows[key]['issued'] = issue
                if name == 'amended':
                    rows[key]['status'] = 'amended'
                if name == 'edit':
                    rows[key]['meta'] = {'lastUpdated': HALF}
                if name == 'effective_half':
                    rows[key]['effectiveDateTime'] = HALF
        valid = name in ('exact', 'early')
        yield case('lab_' + name, rows, {} if valid else NO_LABS, valid)

    for name, end, delta in [
        ('absent', None, NO_ED), ('open', None, NO_ED), ('future', LATE, NO_ED), ('half', HALF, NO_ED),
        ('exact', OFFSET, {'number_emergency': 0}), ('overlap', DURING, {'number_emergency': 0}),
        ('24h', '2025-01-02T00:00:00Z', {}), ('over24', '2025-01-01T23:59:59Z',
                                             {'admission_type': 'missing', 'admission_source': 'missing'}),
    ]:
        rows = normal()
        if name == 'absent':
            del rows['ed']
        else:
            rows['ed'] = encounter('EMER', '2025-01-01T12:00:00Z', end)
        yield case('ed_' + name, rows, delta)

    for name, end, count in [('open', None, 0), ('overlap', DURING, 0), ('future', LATE, 0),
                             ('touch', ADMIT, 0), ('gap24', '2025-01-02T00:00:00Z', 1),
                             ('gap24plus', '2025-01-01T23:59:59Z', 1)]:
        rows = normal()
        rows['prior'] = encounter('IMP', '2024-12-30T00:00:00Z', end)
        yield case('imp_' + name, rows, {'number_inpatient': count})
    rows = normal()
    rows['seg1'] = encounter('IMP', '2024-12-30T00:00:00Z', '2025-01-01T00:00:00Z')
    rows['seg2'] = encounter('IMP', '2025-01-01T00:00:00Z', ADMIT)
    yield case('transfer_chain', rows)
    rows = normal()
    rows['amb']['period']['start'] = '2024-01-03T23:59:59.999999999Z'
    yield case('outside_year', rows, {'number_outpatient': 0})

    for name in ('conflict', 'unlinked', 'ambiguous', 'index_link'):
        rows = normal()
        if name != 'unlinked':
            rows['other'] = encounter('AMB', ADMIT, CUT)
        for key in ('glucose', 'a1c', 'rx', 'repeat'):
            if name == 'conflict':
                rows[key]['encounter'] = {'reference': 'Encounter/other'}
            if name in ('unlinked', 'ambiguous'):
                del rows[key]['encounter']
        valid = name in ('unlinked', 'index_link')
        yield case(name, rows, {} if valid else {**NO_DRUG, **NO_LABS}, valid)

    for name in ('absent', 'late', 'half', 'exact', 'early', 'cancelled', 'edit', 'drug_edit'):
        rows = normal()
        for key in ('rx', 'repeat'):
            if name == 'absent':
                del rows[key]
            elif name == 'cancelled':
                rows[key]['status'] = 'cancelled'
            elif name in ('edit', 'drug_edit'):
                rows['drug' if name == 'drug_edit' else key]['meta'] = {'lastUpdated': HALF}
            else:
                rows[key]['authoredOn'] = {'late': LATE, 'half': HALF, 'exact': OFFSET, 'early': DURING}[name]
        valid = name in ('exact', 'early')
        yield case('rx_' + name, rows, {} if valid else NO_DRUG, valid)

    for name in ('absent', 'onset', 'recorded', 'unknown', 'exact', 'early', 'edit'):
        rows = normal()
        if name == 'absent':
            del rows['dx']
            for key in ('rx', 'repeat'):
                del rows[key]['reasonReference']
        elif name == 'unknown':
            del rows['dx']['recordedDate']
        elif name == 'edit':
            rows['dx']['meta'] = {'lastUpdated': HALF}
        elif name == 'onset':
            rows['dx']['onsetDateTime'] = HALF
        else:
            rows['dx']['recordedDate'] = {'recorded': HALF, 'exact': OFFSET, 'early': DURING}[name]
        valid = name in ('exact', 'early')
        yield case('dx_' + name, rows, {} if valid else NO_DX, valid)

    for name, issued, eligible in [('equal', '2025-01-05T01:00:00.500000000+01:00', True),
                                    ('later', '2025-01-05T00:00:00.500000001Z', False)]:
        rows = normal()
        rows['index']['period']['end'] = HALF
        for key in ('glucose', 'a1c'):
            rows[key]['issued'] = issued
        yield case('nano_' + name, rows, {} if eligible else NO_LABS, eligible)

    # Keep valid results in the baseline. A second, higher result must not replace
    # them before it is released. Both times fall within the same ORM second.
    for name, release in [('absent', None), ('late', HALF), ('timely', OFFSET)]:
        rows = normal()
        if release:
            rows['high'] = lab('2345-7', 350, 'mg/dL')
            rows['latest'] = lab('4548-4', 9, '%')
            for key in ('high', 'latest'):
                rows[key].update(effectiveDateTime='2025-01-04T12:00:00.000000001Z', issued=release)
        delta = dict(num_lab_procedures=4, max_glu_serum='>300', a1c_result='>8') if name == 'timely' else {}
        yield case('extra_' + name, rows, delta)

    for name, start, end, count in [
        ('before', '2024-12-01T00:00:00Z', '2024-12-02T00:00:00Z', 1),
        ('overlap', '2024-12-01T00:00:00Z', DURING, 0),
        ('future', '2024-12-01T00:00:00Z', HALF, 0),
    ]:
        rows = normal()
        rows['amb2'] = encounter('AMB', start, end)
        yield case('outpatient_' + name, rows, {'number_outpatient': 1 + count})

    rows = normal()
    rows['index']['period']['start'] = '2025-01-03T00:00:00.5Z'
    rows['amb']['period']['start'] = '2024-01-04T00:00:00.499999999Z'
    rows['rx']['authoredOn'] = rows['repeat']['authoredOn'] = ADMIT
    yield case('fractional_start', rows, dict(NO_DRUG, number_outpatient=0), False)
