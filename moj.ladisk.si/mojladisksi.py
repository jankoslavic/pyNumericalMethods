import copy
import numpy as np
import os
import json
import threading
import types
from sys import getsizeof
import requests

ALLOWED_TYPES = ['str', 'int', 'float', 'ndarray', 'tuple', 'list', 'dict']
MAX_LEN = 15
MAX_SIZE = 10e3 #bit
CALL_TIMEOUT = 30  # s, maximum time for calling the student's function

int_type_names = [dtype.__name__ for dtype in np.signedinteger.__subclasses__() + np.unsignedinteger.__subclasses__()] + ['int']
float_type_names = [dtype.__name__ for dtype in np.floating.__subclasses__()] + ['float', 'Float', 'Zero']

def pripravi_resitev(answer):
    """
    The function prepares the solution for submission to the server.

    The result is also passed through JSON, so that it contains only types that JSON knows.
    The student's answer already goes through JSON when it is submitted, while the server
    computes its own solution locally and does not serialize it; without this, a tuple would
    stay a tuple on the server but become a list on the student's side, and the comparison
    would fail. The type of the answer is not lost; it is stored in the key 'tip'.
    """
    return json.loads(json.dumps(_pripravi_resitev(answer), default=data_to_json))


def _pripravi_resitev(answer, call_function=True):
    """
    Prepares the solution before it goes through JSON (see `pripravi_resitev`).
    The answer can also be a function (def or lambda): `function` is called without
    arguments, `[function, arguments]` or `(function, arguments)` is called as
    `function(*arguments)` (an argument that is not a tuple is a single argument). The result
    of the call is prepared as if the student had submitted it directly. A function returned
    by the call is not called again (`call_function=False`); a type error is reported instead.
    The naming of the keys is important when checking the answers - it should not be changed!
    The result is: tip                (all)
                   vrednost           (NOT ndarray)
                   dtype              (ndarray)
                   mean               (ndarray)
                   shape              (ndarray)
                   flat               (ndarray)
                   flat_size          (ndarray)
    """
    allowed_types = ', '.join(ALLOWED_TYPES)
    out = dict()

    type_name = type(answer).__name__

    # Only a list/tuple of length 2 with a function in the first place; it would otherwise fail in JSON.
    if (call_function and type_name in ['list', 'tuple'] and len(answer) == 2
            and isinstance(answer[0], types.FunctionType)):
        return _pripravi_resitev(_call_function(answer[0], answer[1]), False)

    if type_name in int_type_names:
        out['tip'] = 'int'
        out['vrednost'] = int(answer)
        return out

    elif type_name in float_type_names:
        out['tip'] = 'float'
        out['vrednost'] = float(answer)
        return out

    elif type_name in ['str', 'list', 'tuple', 'dict']:
        bit_size = getsizeof(answer)
        if bit_size < MAX_SIZE:
            out['tip'] = type_name
            out['vrednost'] = answer
            return out
        elif type_name in ['list', 'tuple'] and len(answer) > MAX_LEN:
            step = len(answer) // MAX_LEN + 1
            out['tip'] = type_name
            out['korak'] = step
            out['vrednost'] = answer[::step]
            return out
        else:
            raise Exception(f'Error: The submitted answer, with a size of {bit_size/1e3:5.2f} kb, exceeds the maximum allowed size {MAX_SIZE/1e3:5.2f} kb.')

    elif type_name in ['ndarray']:
        out.update(prepare_ndarray(answer))
        return out

    elif call_function and isinstance(answer, types.FunctionType):
        return _pripravi_resitev(_call_function(answer, ()), False)

    else:
        raise Exception('Error: result of type \'{0:s}\' does not match the expected types: {1:s}!'.format(type_name, allowed_types))



def _describe_arguments(arguments):
    """Short description of the arguments for the error message (type, and shape for arrays)."""
    descriptions = []
    for a in arguments:
        if isinstance(a, np.ndarray):
            descriptions.append(f'ndarray{a.shape}')
        else:
            descriptions.append(type(a).__name__)
    return '(' + ', '.join(descriptions) + ')'


def _call_function(function, arguments):
    """
    Calls the student's function on a copy of the arguments and returns the result.

    The call runs in a daemon thread, which we wait for at most `CALL_TIMEOUT` seconds. All
    error messages say that the answer was NOT submitted and that the attempt was not used
    (`poslji` calls `pripravi_resitev` before the POST to the server).
    """
    name = getattr(function, '__name__', repr(function))
    not_sent = 'The answer was NOT submitted and the attempt was not used.'
    if not isinstance(arguments, tuple):
        arguments = (arguments,)
    arguments = copy.deepcopy(arguments)
    description = _describe_arguments(arguments)
    state = {}

    def run():
        try:
            state['result'] = function(*arguments)
        except BaseException as e:
            state['error'] = e

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=CALL_TIMEOUT)
    if thread.is_alive():
        raise Exception(f'Error: function \'{name}\' did not return within {CALL_TIMEOUT} s, '
                        f'it probably has an infinite loop. The function may still be running in the background, '
                        f'so restart the kernel. {not_sent}')
    if 'error' in state:
        e = state['error']
        raise Exception(f'Error: calling function \'{name}\' with arguments {description} '
                        f'failed: {type(e).__name__}: {e}. {not_sent}') from e
    if state['result'] is None:
        raise Exception(f'Error: function \'{name}\' returned nothing (None); '
                        f'is a return statement missing? {not_sent}')
    return state['result']


def prepare_ndarray(array, MAX_LEN=15):
    """
    Prepares a numpy.ndarray for submission - flatten, shorten to MAX_LEN, convert to a list
    and pack into a dict (tip:'ndarray', dtype, mean, shape, flat, flat_size).
    The naming of the keys is important when checking the answers - it should not be changed!
    """
    flat = array.flatten()
    inc = 1
    if len(flat) > MAX_LEN:
        inc = len(flat) // MAX_LEN + 1
        flat = flat[::inc]
    flat_list = flat.tolist()
    return {
        'tip': 'ndarray',
        'dtype': array.dtype.name,
        'mean': np.mean(array),
        'shape': array.shape,
        'flat': flat_list,
        'flat_size': len(flat_list),
        'korak': inc
    }


def data_to_json(object):
    """
    Prepares the passed object for JSON serialization. Used in the case when
    an error occurs during conversion of the object to JSON.
    """
    if isinstance(object, np.ndarray):
        return prepare_ndarray(object)

    if isinstance(object, complex):
        return [object.real, object.imag]

    if type(object).__name__ in int_type_names:
        return int(object)

    if type(object).__name__ in float_type_names:
        return float(object)

    raise TypeError(f'Error converting data of type {type(object)} to JSON. Check the submitted answer!')


def poslji(answer, id, st):
    """ The function sends the solution to the server.
    :param answer: variable holding the answer
    :param id: identification number of the problem
    :param st: sequential number of the answer
    """
    url = 'https://moj.ladisk.si/'
    client = requests.session()
    r = client.get(url + 'get_token')
    csrftoken = client.cookies['csrftoken']
    cookies = dict(client.cookies)
    headers = {'Content-type':'application/json', "X-CSRFToken":csrftoken, 'Referer':url}

    data = {
        'sa_id': id,
        'odgovor': pripravi_resitev(answer),
        'st': st,
       }

    json_data = json.dumps(data, default=data_to_json)

    r = requests.post(url + 'StudentData',
                        json=json_data, #json_data, if you need the default data_to_json function
                        headers=headers,
                        cookies=cookies)

    # We print the server's response instead of returning it. The cells in the assignments
    # call `poslji(...)` without `print(...)`, and Jupyter displays the `repr()` of the last
    # expression in a cell, so a multi-line message would be shown with visible `\n` and
    # quotes. On the first answer submitted in an open window, the server also reports that
    # the solving time has started, with a link to the countdown, so the output must be
    # multi-line.
    print(r.json()['status'])
