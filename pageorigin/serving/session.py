"""One long-lived ordered publish and inference session."""
from pageorigin.contracts import InputError, identifier, object_fields
from pageorigin.device import PageDevice
from pageorigin.serving.inbox import Inbox, Publication
from pageorigin.serving.queries import Prediction


class Session:
    def __init__(self):
        self.device = PageDevice()
        self.inbox = Inbox()

    def publish(self):
        staged = self.inbox.entries()
        image = self.device.visible.append_clamped(staged) if staged else None
        return Publication(self.inbox, (name for name, _ in staged), image).install(self.device)

    def dispatch(self, command):
        if not isinstance(command, dict):
            raise InputError('command', 'expected a command object')
        action = command.get('op')
        if action == 'adopt-scores':
            object_fields(command, ('op', 'scores'))
            return self.inbox.stage(command['scores'], self.device.visible)
        if action == 'publish':
            object_fields(command, ('op',))
            return self.publish()
        if action == 'predict':
            object_fields(command, ('op', 'rows'))
            return Prediction.from_page(self.device.visible, command['rows']).to_result()
        if action == 'attach':
            object_fields(command, ('op', 'reader', 'row'))
            return self.device.attach(identifier(command['reader'], 'reader'), identifier(command['row'], 'row'))
        if action == 'read-attached':
            object_fields(command, ('op', 'reader'))
            return self.device.read(identifier(command['reader'], 'reader'))
        if action == 'release':
            object_fields(command, ('op', 'reader'))
            return self.device.release(identifier(command['reader'], 'reader'))
        raise InputError('operation', 'unknown operation')
